import argparse
import os
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')     # pip torch + Anaconda MKL in one process (see train_ppo.py)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from gym_wrapper import HelioAimingGym
from policy_network import HeliostatPolicy, MIRROR_FEATURES
from train_ppo import load_matching
from functions_4_environment import hours_above, DNI_LABEL, WEATHER_YEAR_DEFAULT


#--- One run through the operating hours of a day. policy: the agent; fixed_action: a pattern held all day; neither: the start pattern held.
#    A held pattern is held in every step: no rule parks it after a stop (up to Dec 21 every second mirror waited on standby in the time off,
#    knowledge the agent has to learn by itself). Returns one row per step with the metrics, the menu counts and the aim points changed
def run_day(env, policy = None, fixed_action = None, start = 'by_time', deterministic = True):
    obs, _ = env.reset(seed = 0, options = dict(start = start))
    held = env.env.choice.copy() if fixed_action is None else np.asarray(fixed_action)
    hidden = policy.initial_hidden(1) if policy else None
    mask = torch.ones(1)
    n_points = env.env.n_actions
    rows = []
    while True:
        if policy:
            action, _, _, hidden = policy.act(torch.as_tensor(obs[None], dtype = torch.float32), hidden, mask, deterministic = deterministic)
            action = action[0].numpy()
        else:
            action = held
        n_changed = int(np.sum(action != env.env.choice))
        obs, reward, terminated, truncated, info = env.step(action)
        counts = np.bincount(env.env.choice, minlength = n_points)
        rows.append(dict(hour = env.env.hour, reward = reward, why = info['why'], over_temp = info['over_temp'], n_changed = n_changed,
                         **{k: v for k, v in info.items() if np.isscalar(v) and not isinstance(v, str) and k != 'reward'},
                         **{f'p{k}': int(c) for k, c in enumerate(counts)}))
        if terminated or truncated:
            break
    return pd.DataFrame(rows)


#--- A baseline that survives the day: every mirror on the center, the n_parked nearest the tower in standby.
#    n_parked is the smallest of the candidates that keeps the SNOUT T + dT under the margin after one step at solar noon
def parked_center_action(env, n_parked):
    action = np.full(env.env.n, env.env.center_point)
    nearest = np.argsort(np.linalg.norm(env.env.kin.pos[:, :2], axis = 1))[:n_parked]
    action[nearest] = env.env.standby_point
    return action

def find_parked_baseline(env, day, candidates = (0, 20, 40, 60, 80, 100, 120), margin_c = 1190.0):
    for n_parked in candidates:
        env.reset(seed = 0, options = dict(day = day, hour_range = (12.0, 12.0), start = 'center'))
        _, _, _, _, info = env.step(parked_center_action(env, n_parked))
        snout_trip = info['over_temp'] == 'wall_over_temp'
        print(f'   baseline search: {n_parked:3d} parked -> SNOUT T + dT {info["snout_wall_max_c"]:6.0f} C at noon' + ('  (trip)' if snout_trip else ''), flush = True)
        if not snout_trip and info['snout_wall_max_c'] < margin_c:
            return n_parked
    return candidates[-1]


#------------------------------------------------------------------------------
#------------------------------------------------------------------------------
#--- The trained agent through whole days against patterns held fixed; writes day_<day>_<name>.csv and day_<day>.png per day, a summary at the end
#      python evaluate_day.py C:\...\gpu_02\final.pt --days 355 172
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('checkpoint')
    p.add_argument('--days', type = int, nargs = '+', default = [355, 172])
    p.add_argument('--dt-min', type = float, default = 5.0)
    p.add_argument('--min-el', type = float, default = 15.0, help = 'degrees; the day runs from the sun reaching this elevation to the sun dropping below it, as training did')
    p.add_argument('--wall-limit', type = float, default = 1200.0, help = 'C, SNOUT. The back-wall limit is AimingEnv.back_wall_limit_c')
    p.add_argument('--nray', type = float, default = 1e6)
    p.add_argument('--parked', type = int, default = -1, help = 'mirrors in standby for the parked-center baseline; -1 = find the smallest that survives noon')
    p.add_argument('--stochastic', action = 'store_true')
    p.add_argument('--year', type = int, default = WEATHER_YEAR_DEFAULT, help = 'weather year of the NSRDB file (measured DNI only)')
    p.add_argument('--start', default = 'by_time', choices = ['by_time', 'standby', 'center'], help = 'first aiming of the day for the agent: by_time = as in training, from standby with a cold SNOUT because the run begins the day; standby or center force one')
    p.add_argument('--out', default = '.', help = 'folder for the csv, png and summary files; made if missing, so two runs can keep their own')
    args = p.parse_args()
    os.makedirs(args.out, exist_ok = True)

    state = torch.load(args.checkpoint, map_location = 'cpu', weights_only = False)
    policy = None                                                                     # Built with the first environment: the observation may have grown since the checkpoint (weather block)

    summary = []
    for day in args.days:
        first, last = hours_above(day, args.min_el)
        minutes = int((last - first) * 60)
        env = HelioAimingGym(env_kwargs = dict(dt_min = args.dt_min, nray = args.nray, episode_minutes = minutes, wall_limit_c = args.wall_limit, sun_min_el = args.min_el),
                             reset_kwargs = dict(day = day, hour_range = (first, first), year = args.year))
        env.env.over_temp_stops = False                                               # A wall over its limit does not end the day here: the step is marked and counted, so every run covers the whole day
        back_wall_limit_c = env.env.back_wall_limit_c
        grid = env.env.grid
        if policy is None:
            n_plant = env.observation_space.shape[0] - MIRROR_FEATURES * env.env.n
            policy = HeliostatPolicy(state['positions'], state['n_points'], n_plant = n_plant, embed = state['embed'], hidden = state['hidden'])
            resized = load_matching(policy, state['policy'])                          # An older checkpoint gets zero weights for the new features
            policy.eval()
            if resized:
                print('checkpoint older than the observation, padded:', ', '.join(resized))
        print(f'\nday {day} ({DNI_LABEL}, {args.year}): sun above {args.min_el:.0f} deg from {first:.2f} to {last:.2f} h, {minutes // int(args.dt_min)} steps of {args.dt_min:g} min', flush = True)

        n_parked = args.parked if args.parked >= 0 else find_parked_baseline(env, day)
        parked = parked_center_action(env, n_parked)

        agent = run_day(env, policy, start = args.start, deterministic = not args.stochastic)
        runs = [('trained agent' + (', stochastic' if args.stochastic else ', deterministic'), 'agent', agent),
                (f'all on the center, {n_parked} nearest parked, held', 'parked', run_day(env, fixed_action = parked)),
                ('image-size rule, held', 'rule', run_day(env, start = 'spread'))]
        for label, name, log in runs:
            log.to_csv(os.path.join(args.out, f'day_{day}_{name}.csv'), index = False)
            energy = log.particle_kw.sum() * args.dt_min / 60.0
            over = {key: int((log.over_temp == reason).sum()) for key, reason in (('snout_over', 'wall_over_temp'), ('bare_wall_over', 'back_wall_over_temp'), ('curtain_on_wall_over', 'back_wall_over_temp_curtain_on'))}   # Steps with a wall over its limit, by wall
            summary.append(dict(day = day, run = name, kwh = energy, steps = len(log), ended = log.why.iloc[-1], hours = log.hour.iloc[-1] - first, **over,
                                mean_snout_c = log.snout_wall_max_c.mean(), max_snout_c = log.snout_wall_max_c.max(), max_back_wall_c = log.back_wall_c.max(),
                                changed_per_step = log.n_changed.mean(), standby = log.n_standby.mean()))
            print(f'   {name:7s}: {energy:7.0f} kWh in {len(log):3d} steps, SNOUT T + dT mean {log.snout_wall_max_c.mean():5.0f} max {log.snout_wall_max_c.max():5.0f} C, back wall max {log.back_wall_c.max():5.0f} C, '
                  f'{log.n_changed.mean():.1f} aim points changed per step, ended: {log.why.iloc[-1]}; steps over a limit: SNOUT {over["snout_over"]}, '
                  f'bare back wall {over["bare_wall_over"]}, back wall with the curtain on {over["curtain_on_wall_over"]}', flush = True)

        #--- Figure: power to the particles, SNOUT T + dT, back wall, and where the agent sends the mirrors through the day
        left = [k for k, (dx, dv) in enumerate(grid) if dx < -0.1]
        right = [k for k, (dx, dv) in enumerate(grid) if dx > 0.1]
        middle = [k for k, (dx, dv) in enumerate(grid) if abs(dx) <= 0.1 and k != env.env.center_point]
        fig, (ax_dni, *axes) = plt.subplots(6, 1, figsize = (14, 18), sharex = True, gridspec_kw = dict(height_ratios = [0.6, 1, 1, 1, 1, 1]))
        ax_dni.plot(agent.hour, agent.dni_clear_w_m2, '--', color = 'gray', label = 'clear-sky model')
        ax_dni.plot(agent.hour, agent.dni_w_m2, 'k.-', ms = 4, label = DNI_LABEL)
        step_hours = args.dt_min / 60.0
        off_label = 'agent: curtain off'
        for hour, off_share in zip(agent.hour, agent.curtain_off):                   # A row is the end of its step; the curtain is off from the start of the step for off_share of it
            if off_share > 0:
                ax_dni.axvspan(hour - step_hours, hour - step_hours * (1.0 - off_share), color = 'tab:red', alpha = 0.15, lw = 0, label = off_label)
                off_label = None
        ax_dni.set_ylabel('DNI (W/m2)'); ax_dni.set_ylim(0, 1100)
        for label, name, log in runs:
            snout_over = log.over_temp == 'wall_over_temp'
            wall_over = log.over_temp.str.startswith('back_wall')
            axes[0].plot(log.hour, log.particle_kw, 'o-', ms = 3, label = label)
            axes[1].plot(log.hour, log.snout_wall_max_c, 'o-', ms = 3, label = label)
            axes[1].plot(log.hour[snout_over], log.snout_wall_max_c[snout_over], 'kx', ms = 9, mew = 2, zorder = 5)
            axes[2].plot(log.hour, log.back_wall_c, 'o-', ms = 3, label = label)
            axes[2].plot(log.hour[wall_over], log.back_wall_c[wall_over], 'kx', ms = 9, mew = 2, zorder = 5)
        for ax, limit_c in ((axes[1], args.wall_limit), (axes[2], back_wall_limit_c)):
            ax.axhline(limit_c, color = 'k', ls = '--', label = f'{limit_c:.0f} C limit')
            ax.plot([], [], 'kx', ms = 9, mew = 2, label = 'step over the limit')
        axes[3].plot(agent.hour, agent[f'p{env.env.center_point}'], 'o-', ms = 3, color = 'k', label = 'center point')
        axes[3].plot(agent.hour, agent[[f'p{k}' for k in left]].sum(axis = 1), 'o-', ms = 3, color = 'tab:blue', label = 'left column')
        axes[3].plot(agent.hour, agent[[f'p{k}' for k in right]].sum(axis = 1), 'o-', ms = 3, color = 'tab:red', label = 'right column')
        axes[3].plot(agent.hour, agent[[f'p{k}' for k in middle]].sum(axis = 1), 'o-', ms = 3, color = 'tab:gray', label = 'middle column, off center')
        axes[3].plot(agent.hour, agent[f'p{env.env.standby_point}'], 'o-', ms = 3, color = 'tab:green', label = 'standby')
        axes[4].bar(agent.hour, agent.n_changed, width = 0.6 * args.dt_min / 60, color = 'tab:green', alpha = 0.7)
        axes[0].set_ylabel('power to the particles (kW)'); axes[1].set_ylabel('SNOUT wall max\nT + dT (C)'); axes[2].set_ylabel('back wall max (C)')
        axes[3].set_ylabel('agent: heliostats\nper menu column'); axes[4].set_ylabel('agent: aim points\nchanged in the step')
        axes[4].set_xlabel('solar hour')
        for ax in (ax_dni, *axes):
            ax.grid(alpha = 0.3)
        for ax in (ax_dni, *axes[:4]):
            ax.legend(fontsize = 9, loc = 'upper left', bbox_to_anchor = (1.01, 1.0), frameon = False)
        ax_dni.set_title(f'Day {day}, {DNI_LABEL} {args.year}: the trained agent through the operating hours, {args.nray:.0e} rays per step')
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, f'day_{day}.png'), dpi = 150, bbox_inches = 'tight')
        env.close() if hasattr(env, 'close') else None

    summary = pd.DataFrame(summary)
    pd.set_option('display.width', 200)
    print('\n', summary.round(1).to_string(index = False))
    summary.to_csv(os.path.join(args.out, 'day_summary.csv'), index = False)

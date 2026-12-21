import argparse
import os
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')     # pip torch + Anaconda MKL in one process (see train_ppo.py)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from gym_wrapper import HelioAimingGym
from policy_network import HeliostatPolicy
from reward import WEIGHTS
from receiver_soltrace import curtain_flux


#--- One episode with a policy (sampled or most probable actions) or with the starting aim points held fixed (policy = None); returns a log per step
def run_episode(env, policy = None, start = 'spread', seed = 0, deterministic = True):
    obs, _ = env.reset(seed = seed, options = dict(start = start))
    hidden = policy.initial_hidden(1) if policy else None
    mask = torch.ones(1)
    rows, flux_maps = [], []
    while True:
        if policy:
            action, _, _, hidden = policy.act(torch.as_tensor(obs[None], dtype = torch.float32), hidden, mask, deterministic = deterministic)
            action = action[0].numpy()
        else:
            action = env.env.choice                                            # Keep the starting aim points all episode
        n_changed = int(np.sum(action != env.env.choice))
        obs, reward, terminated, truncated, info = env.step(action)
        rows.append(dict(hour = env.env.hour, reward = reward, why = info['why'], n_changed = n_changed,
                         **{k: v for k, v in info.items() if np.isscalar(v) and not isinstance(v, str) and k != 'reward'}))
        flux_maps.append(curtain_flux(env.env.PT, env.env.field.curtain))    # The curtain flux map of this step (kW/m2), from the trace still in PT
        if terminated or truncated:
            break
    log = pd.DataFrame(rows)
    log.attrs['flux_maps'] = flux_maps
    return log


#------------------------------------------------------------------------------
#------------------------------------------------------------------------------
#--- Compare a trained policy with the simple aiming it starts from (every heliostat on the aperture center, left there), same day, hour and rays
#      python evaluate_episode.py runs/night_09/checkpoint.pt --stochastic
#      add --rule for the image-size rule as a third line; writes eval_<name>.csv and eval_agent_vs_center.png
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('checkpoint')
    p.add_argument('--day', type = int, default = 355)
    p.add_argument('--hour', type = float, default = 10.0)
    p.add_argument('--minutes', type = int, default = 180)
    p.add_argument('--dt-min', type = float, default = 5.0)
    p.add_argument('--wall-limit', type = float, default = 1200.0, help = 'C; use the value the agent was trained with (night_08_nolimit: 1500)')
    p.add_argument('--nray', type = float, default = 1e6, help = 'rays per trace; 1e6 for reporting')
    p.add_argument('--rule', action = 'store_true', help = 'also run the image-size rule (spread by distance) as a third line')
    p.add_argument('--stochastic', action = 'store_true', help = 'sample the actions as in training instead of taking the most probable point; the fair view of an undecided policy')
    p.add_argument('--tag', default = '', help = 'name for the output files; default day<day>_h<hour>')
    args = p.parse_args()
    tag = args.tag or f'day{args.day}_h{args.hour:g}'

    #--- Policy from the checkpoint
    state = torch.load(args.checkpoint, map_location = 'cpu', weights_only = False)
    policy = HeliostatPolicy(state['positions'], state['n_points'], n_plant = state['n_plant'], embed = state['embed'], hidden = state['hidden'])
    policy.load_state_dict(state['policy'])
    policy.eval()

    #--- Environment on the chosen day and hour
    env = HelioAimingGym(env_kwargs = dict(dt_min = args.dt_min, nray = args.nray, episode_minutes = args.minutes, wall_limit_c = args.wall_limit),
                         reset_kwargs = dict(day = args.day, hour_range = (args.hour, args.hour)))
    assert policy.n == env.env.n, f'checkpoint was trained with {policy.n} heliostats, this field has {env.env.n}'
    assert state['n_points'] == env.env.n_actions, f"checkpoint was trained with {state['n_points']} actions per heliostat, the environment now has {env.env.n_actions}"

    #--- The episodes: all on center (fixed), the agent from the center, optionally the image-size rule
    runs = [('all on the center point, fixed', 'center', run_episode(env, None, start = 'center')),
            ('trained agent, from the center point' + (' (sampled actions)' if args.stochastic else ''), 'agent', run_episode(env, policy, start = 'center', deterministic = not args.stochastic))]
    if args.rule:
        runs.insert(0, ('image-size rule, fixed', 'rule', run_episode(env, None, start = 'spread')))
    for label, name, log in runs:
        log.to_csv(f'eval_{tag}_{name}.csv', index = False)
    agent = runs[-1][2]

    #--- Figure: reward, the terms, heliostats in standby, aim-point move, aim points changed, SNOUT damage, SNOUT maximum (T + dT), step by step
    fig, axes = plt.subplots(8, 1, figsize = (12, 20), sharex = True)
    for ax, column, ylabel in zip(axes, ['reward', 'optical_efficiency', 'thermal_efficiency', 'n_standby', 'aim_move', 'n_changed', 'snout_damage', 'snout_wall_max_c'],
                                  ['reward', 'optical efficiency', 'thermal efficiency', 'heliostats in standby\n(of 218)', 'aim-point move\n(0 none, 1 a full diagonal)',
                                   'aim points changed\nin the step (of 218)', 'SNOUT damage rate\n(1 at the limit)', 'SNOUT wall max\nT + dT (C)']):
        for label, name, log in runs:
            if column == 'n_changed':
                ax.bar(log.hour, log[column], width = 0.025, alpha = 0.6, label = label)
            else:
                ax.plot(log.hour, log[column], 'o-', ms = 3, label = label)
        ax.set_ylabel(ylabel); ax.grid(alpha = 0.3)
    axes[4].text(0.01, 0.95, 'a hop between neighbouring menu points counts 0.27 for that mirror, a move to or from standby 1; sun tracking counts 0', transform = axes[4].transAxes, va = 'top', fontsize = 9, color = 'gray')
    axes[6].axhline(0.1, color = 'gray', ls = ':', label = '1100 C')
    axes[-1].axhline(1200, color = 'k', ls = '--', label = '1200 C stop')
    axes[0].legend(loc = 'upper left', bbox_to_anchor = (1.01, 1.0), frameon = False)
    axes[-1].set_xlabel('solar hour')
    axes[0].set_title(f'Day {args.day}, start {args.hour:.1f} h: agent vs all on the center point')
    fig.savefig(f'eval_{tag}_steps.png', dpi = 150, bbox_inches = 'tight')

    #--- Figure: the curtain flux map of each run at the first step, mid episode and the last step, one color scale for all
    curtain = env.env.field.curtain
    aperture_w, aperture_h = env.env.field.aperture_width, env.env.field.aperture_height
    picks = lambda maps: [(0, 'first step'), (len(maps) // 2, 'mid episode'), (len(maps) - 1, 'last step')]
    vmax = max(m.max() for label, name, log in runs for m in log.attrs['flux_maps'])
    fig, axes = plt.subplots(len(runs), 3, figsize = (12.5, 4.3 * len(runs)), squeeze = False, constrained_layout = True)
    for row, (label, name, log) in zip(axes, runs):
        maps = log.attrs['flux_maps']
        for ax, (k, when) in zip(row, picks(maps)):
            image = ax.imshow(maps[k], origin = 'upper', vmin = 0, vmax = vmax, cmap = 'inferno',
                              extent = [-curtain['width'] / 2, curtain['width'] / 2, -curtain['height'] / 2, curtain['height'] / 2])
            ax.add_patch(plt.Rectangle((-aperture_w / 2, -curtain['height'] / 2), aperture_w, aperture_h, fill = False, ls = '--', color = 'w', lw = 1))   # The aperture, bottom level with the curtain bottom
            ax.set_title(f"{label.split(',')[0]}, {when}, {log.hour.iloc[k]:.2f} h\npeak {maps[k].max():.0f} kW/m², {log.power_kw.iloc[k]:.0f} kW on the curtain", fontsize = 9)
            ax.set_xlabel('sideways (m)'); ax.set_ylabel('up (m)')
    fig.colorbar(image, ax = axes, fraction = 0.025, label = 'absorbed flux (kW/m²)')
    fig.suptitle(f'Day {args.day}, start {args.hour:.1f} h: curtain flux maps (dashed: the aperture)')
    fig.savefig(f'eval_{tag}_flux.png', dpi = 150)

    #--- Summary per episode
    for label, name, log in runs:
        energy_kwh = log.particle_kw.sum() * args.dt_min / 60.0                       # Heat into the particles over the episode
        print(f"{name:6s}: {energy_kwh:7.0f} kWh to the particles in {len(log)} steps, peak flux {log.peak_kw_m2.max():.0f} kW/m², "
              f"mean reward {log.reward.mean():.3f}, eta_opt {log.optical_efficiency.mean():.3f}, eta_th {log.thermal_efficiency.mean():.3f}, "
              f"product {log.efficiency_product.mean():.3f}, standby {log.n_standby.mean():.1f} heliostats, "
              f"aim move {log.aim_move.mean():.4f} (reward cost {WEIGHTS['w_move'] * log.aim_move.mean():.4f}), "
              f"SNOUT damage {log.snout_damage.mean():.3f} (reward cost {WEIGHTS['w_damage'] * log.snout_damage.mean():.4f}), "
              f"aim points changed per step {log.n_changed.mean():.1f}, max wall {max(log.wall_max_c.max(), log.snout_wall_max_c.max()):.0f} C, ended: {log.why.iloc[-1]}")
    print(f"agent changed on average {agent.n_changed.mean():.1f} aim points per step")
    print(f"optical chain, agent episode means: cosine and shading {agent.cosine_shading_efficiency.mean():.3f} x blocking {agent.blocking_efficiency.mean():.3f} "
          f"x reflection and attenuation {agent.reflection_attenuation_efficiency.mean():.3f} x intercept {agent.intercept.mean():.3f} = {agent.optical_efficiency.mean():.3f}")
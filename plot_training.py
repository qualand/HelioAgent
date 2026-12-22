import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

LOG = sys.argv[1] if len(sys.argv) > 1 else 'log.csv'
OUT = sys.argv[2] if len(sys.argv) > 2 else 'training_summary.png'
WINDOW = 10                                          # Updates in the running mean
MAX_ENTROPY = np.log(16)                             # 16 actions per heliostat: 15 menu points and standby
W_MOVE, W_DAMAGE, ACTIVATION_K = 0.1, 0.3, 60000.0  # reward.WEIGHTS, for the legend
W_EXPOSURE = 0.3                                     # reward.WEIGHTS['w_exposure']; gpu_06 and gpu_07 used 1.5
BACK_WALL_LIMIT_C = 1100                             # AimingEnv.back_wall_limit_c from Dec 22 on; the runs before shared the 1200 of the SNOUT
D_1100 = np.exp(ACTIVATION_K * (1 / 1473.15 - 1 / 1373.15))   # Damage rate at 1100 C
FLOW_ON_PER_DNI = 0.00107                            # Share of steps with flow per W/m2 of mean DNI when no mirror parks: fitted on gpu_06 (flow on = 0.00107 x DNI, +-0.06 per update)

#--- One row per update, as train_ppo.py writes it; a run resumed from checkpoint.pt appends its updates again, the last copy of each update is the one kept
log = pd.read_csv(LOG).drop_duplicates('update', keep = 'last').sort_values('update').reset_index(drop = True)
steps = log['steps']
per_update = int(np.diff(steps).mean())
n_envs = per_update // 24
smooth = lambda column: log[column].rolling(WINDOW, center = True, min_periods = 1).mean()

has_parking = 'standby_stopped' in log.columns        # Logged from gpu_07 on: the runs with the second head for the stopped steps
fig = plt.figure(figsize = (17, 13 if has_parking else 9))
grid = fig.add_gridspec(3 if has_parking else 2, 2)
ax_reward, ax_terms, ax_temp, ax_entropy = (fig.add_subplot(grid[row, column]) for row in (0, 1) for column in (0, 1))
ax_parking = fig.add_subplot(grid[2, :]) if has_parking else None       # Full width under the four panels
axes = [ax for ax in (ax_reward, ax_terms, ax_temp, ax_entropy, ax_parking) if ax is not None]

#--- Reward per step, with the kinds of trip marked along the bottom
ax_reward.plot(steps, log['reward_mean'], color = 'tab:green', lw = 1)
ax_reward.plot(steps, smooth('reward_mean'), color = 'tab:green', lw = 3, label = f'{WINDOW}-update mean')
snout_trips = log[log['shutdowns'] > 0]
wall_trips = log[log['exposures'] > 0]
has_curtain_on_trips = 'curtain_on_trips' in log.columns        # Logged from Dec 22 on: back wall over its limit behind the running curtain
curtain_on_trips = log[log['curtain_on_trips'] > 0] if has_curtain_on_trips else log.iloc[:0]
low = log['reward_mean'].min()
ax_reward.plot(snout_trips['steps'], np.full(len(snout_trips), low - 0.02), '|', color = 'tab:red', ms = 8, mew = 1.2, label = 'updates with a SNOUT trip')
ax_reward.plot(wall_trips['steps'], np.full(len(wall_trips), low - 0.04), '|', color = 'tab:brown', ms = 8, mew = 1.2, label = 'updates with a bare back-wall trip (curtain off, field not parked)')
if has_curtain_on_trips:
    ax_reward.plot(curtain_on_trips['steps'], np.full(len(curtain_on_trips), low - 0.06), '|', color = 'tab:purple', ms = 8, mew = 1.2, label = 'updates with a back-wall trip behind the running curtain (weak light)')
ax_reward.set_title(f'reward per step, averaged over the {per_update} steps of each update')
ax_reward.text(0.02, 0.95, f"{int(log['shutdowns'].sum())} SNOUT trips\n{int(log['exposures'].sum())} bare back-wall trips\n" + (f"{int(log['curtain_on_trips'].sum())} with the curtain on\n" if has_curtain_on_trips else '')
               + f"in {int((per_update / log['episode_steps']).sum())} episodes\n"
               f"curtain off {100 * log['curtain_off'].mean():.0f} % of the time", transform = ax_reward.transAxes, color = 'tab:red', fontsize = 10, va = 'top')
ax_reward.set_ylim(low - 0.09, log['reward_mean'].max() + 0.16)                 # Room above the curve for the counts and the legend
ax_reward.legend(loc = 'upper right', fontsize = 9)

#--- The terms the reward is made of: r = eta_opt x eta_th - w_move m - w_damage (d_snout + d_backwall)
def mean_line(ax, column, color, label, lw = 2):
    ax.plot(steps, smooth(column), color = color, lw = lw, label = label)

mean_line(ax_terms, 'thermal_efficiency', 'tab:blue', 'thermal efficiency  η_th')
mean_line(ax_terms, 'optical_efficiency', 'tab:orange', 'optical efficiency  η_opt')
mean_line(ax_terms, 'efficiency_product', 'tab:green', 'η_opt × η_th  (the heat term, weight +1)', lw = 2.5)
mean_line(ax_terms, 'snout_damage', 'tab:red', f'SNOUT damage rate  d  (weight −{W_DAMAGE})')
mean_line(ax_terms, 'exposure_damage', 'tab:brown', f'bare back-wall damage rate, curtain off  (weight −{W_EXPOSURE})')
mean_line(ax_terms, 'aim_move', 'tab:gray', f'aim-point move  m  (weight −{W_MOVE})')
mean_line(ax_terms, 'standby_fraction', 'k', 'fraction of mirrors in standby')
ax_terms.set_ylim(0, 1.3)
ax_terms.set_title(f'reward terms, averaged over the {per_update} steps of each update ({WINDOW}-update mean)')
ax_terms.legend(loc = 'upper right', fontsize = 9, ncol = 2)

#--- Hottest cells; the SNOUT line is T + dT, what the limit and the reward see
mean_line(ax_temp, 'wall_max_c', 'tab:orange', 'hottest receiver wall cell (back wall while the flow is stopped)')
mean_line(ax_temp, 'snout_wall_max_c', 'tab:red', 'hottest SNOUT cell, T + dT (what the limit sees)', lw = 1.6)
ax_temp.axhline(1200, color = 'k', ls = '--', lw = 1.2, label = '1200 °C: SNOUT limit, the episode ends above it')
ax_temp.axhline(BACK_WALL_LIMIT_C, color = 'tab:orange', ls = '--', lw = 1.2, label = f'{BACK_WALL_LIMIT_C} °C: back-wall limit (runs from Dec 22 on); SNOUT damage rate there d = {D_1100:.2f}')
coolest = min(smooth('snout_wall_max_c').min(), smooth('wall_max_c').min())
ax_temp.set_ylim(min(700, 100 * np.floor((coolest - 200) / 100)), 1250)          # Room under the lines for the legend
ax_temp.set_title(f'hottest cell at each step, {WINDOW}-update mean (°C); the dips are cloudy updates')
ax_temp.legend(loc = 'lower right', fontsize = 9)

#--- Policy entropy, with the entropy coefficient that drives it down
ax_entropy.plot(steps, log['entropy'], color = 'tab:purple', lw = 1.5, label = 'policy entropy')
ax_entropy.axhline(MAX_ENTROPY, color = 'gray', ls = '--', lw = 1)
ax_entropy.set_ylim(0, 3.0)
ax_entropy.set_title(f'policy entropy ({MAX_ENTROPY:.2f} = undecided between the 16 actions, 0 = always the same one)')
ax_coef = ax_entropy.twinx()
ax_coef.plot(steps, log['ent_coef'], color = 'tab:purple', lw = 1, ls = ':', label = 'entropy coefficient c₂ (right axis)')
ax_coef.set_ylim(0, 0.035)
ax_coef.set_ylabel('entropy coefficient c₂')
handles = ax_entropy.get_legend_handles_labels()[0] + ax_coef.get_legend_handles_labels()[0]
ax_entropy.legend(handles = handles, loc = 'upper right', fontsize = 9)

#--- Parking while the flow is stopped, and what it costs in flow time
if has_parking:
    stopped = log['curtain_off'].rolling(WINDOW, center = True, min_periods = 1).sum()
    parked = (log['standby_stopped'] * log['curtain_off']).rolling(WINDOW, center = True, min_periods = 1).sum() / stopped.clip(lower = 1e-9)   # Weighted by the stopped steps of each update
    expected = 1.0 - (FLOW_ON_PER_DNI * log['dni_w_m2']).clip(upper = 1.0)
    ax_parking.plot(steps, parked, color = 'k', lw = 2.5, label = 'share of the field on standby while the flow is stopped')
    ax_parking.plot(steps, smooth('curtain_off'), color = 'tab:blue', lw = 2, label = 'share of the steps with the flow stopped')
    ax_parking.plot(steps, expected.rolling(WINDOW, center = True, min_periods = 1).mean(), color = 'tab:blue', lw = 1.5, ls = '--', label = 'the same if no mirror parked: the weather alone (from gpu_06)')
    ax_parking.axhline(1 / 16, color = 'gray', ls = ':', lw = 1.2, label = '1 in 16: standby by chance, an untrained head')
    ax_parking.set_ylim(0, 1.25)
    ax_parking.set_title(f'parking while the flow is stopped ({WINDOW}-update mean); the gap between the two blue lines is flow time lost')
    ax_parking.legend(loc = 'upper left', fontsize = 9, ncol = 2)

for ax in axes:
    ax.grid(alpha = 0.3)
for ax in ((ax_parking,) if has_parking else (ax_temp, ax_entropy)):
    ax.set_xlabel(f'environment steps (one update = {n_envs} environments × 24 steps)')
fig.tight_layout()
fig.savefig(OUT, dpi = 150)
print('saved', OUT)

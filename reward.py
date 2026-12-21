import numpy as np


#--- Reward constants: the only place they are set. AimingEnv copies them into env.weights (plus wall_limit_c) and passes them to score and local_credit.
#    Every term is a fraction of the heat a perfect step would deliver (eta_opt x eta_th = 1), so each weight reads as "what this costs in heat"
WEIGHTS = dict(
    w_move = 0.1,              # Cost of every mirror moving its aim point one aperture diagonal in one step. By motor energy it would be about 1e-4;
                               # 0.1 stands for wear and for not chattering: one mirror's hop between neighbouring menu points costs a tenth of its own credit
    w_damage = 0.3,            # Cost of one step with the hottest SNOUT cell at the limit: 0.3 of a perfect step's heat. 0.015 at 1100 C, 0.07 at 1150 C (gpu_02 used 0.2)
    w_exposure = 1.5,          # Cost of one step with the bare back wall at the limit (flow stopped, light through the aperture). Five times w_damage, so that a hot
                               # restart costs more than parking half of the field and bringing it back (0.027): 0.015 at 1050 C, 0.08 at 1100 C, 0.36 at 1150 C,
                               # 0.76 at 1176 C. It was w_damage (0.3) up to gpu_05, and the agent never parked
    activation_k = 60000.0,    # E_a / R (K) of the Arrhenius damage rate: E_a = 500 kJ/mol, the crystallization of fused silica (RSLE-57) into cristobalite,
                               # 400 to 560 kJ/mol in Wang et al. 2008 and Breneman and Halloran 2014. Halves every 25 C below 1200 C: d = 0.24 at 1150 C, 0.05 at 1100 C (gpu_02 used 46000)
    move_scale_m = 1.87,       # Aperture diagonal (m): a move this long or longer counts as 1; a hop between neighbouring menu points about 0.27
    standby_move = 0.27,       # Cost of a move to or from standby, in diagonals: 1 = capped like any long move (gpu_03, never parked), 0.27 = one hop, 0 = free
)


#--- Reward of one step from the metrics the environment produced: r = eta_opt x eta_th - w_move * m - w_damage * d(T) - w_exposure * d(T_bw)
#    eta_opt x eta_th = particle power / (DNI x mirror area): the heat delivered over the heat available, the quantity the plant sells.
#              A heliostat in standby lowers it directly, so standby is used only when it saves more than it costs
#    m       = aim-point move, the mean over mirrors of (distance the aim point moved on the aperture plane / aperture diagonal), capped at 1 per
#              mirror; sun tracking moves no aim point and costs nothing
#    d(T)    = Arrhenius damage rate of the hottest SNOUT cell (T + dT of its ray-count uncertainty) relative to the rate at the limit:
#              d = exp[(E_a/R)(1/T_lim - 1/T)], defined at every temperature, 1 at the limit. Replaces the margin band that started at 1100 C
#    d(T_bw) = the same rate for the bare back wall, counted only in steps when the particle curtain is off: light through the aperture then
#              heats the wall within the step, and the agent pays for it, with its own weight w_exposure, until the mirrors are on standby
#    The shutdown penalty (-2 when a wall passes the limit) is added by gym_wrapper, which owns the episode end
def score(metrics, w_move, w_damage, w_exposure, activation_k, wall_limit_c, **unused):
    optical_efficiency = metrics['optical_efficiency']
    thermal_efficiency = metrics['thermal_efficiency']
    efficiency_product = optical_efficiency * thermal_efficiency
    aim_move = metrics['aim_move']
    snout_damage = damage(metrics['snout_wall_max_c'], wall_limit_c, activation_k)
    exposure_damage = damage(metrics['back_wall_c'], wall_limit_c, activation_k) if metrics['curtain_off'] else 0.0
    reward = efficiency_product - w_move * aim_move - w_damage * snout_damage - w_exposure * exposure_damage
    terms = dict(optical_efficiency = optical_efficiency, thermal_efficiency = thermal_efficiency, efficiency_product = efficiency_product,
                 aim_move = aim_move, motor_travel = metrics['motor_travel'], snout_damage = snout_damage, exposure_damage = exposure_damage)
    return reward, terms


#--- Damage rate at temperature_c relative to the rate at wall_limit_c (Arrhenius), temperatures in C, computed in K. Capped at 1: above the
#    limit the episode ends with the shutdown penalty, and an uncapped rate (12 at 1300 C, 6000 at 1600 C) would swamp the value estimates
def damage(temperature_c, wall_limit_c, activation_k):
    return float(min(np.exp(activation_k * (1.0 / (wall_limit_c + 273.15) - 1.0 / (temperature_c + 273.15))), 1.0))


#--- Credit of each heliostat: how much of the reward the field would lose if this one mirror went to standby (a difference reward,
#    Wolpert and Tumer 2001), term by term:
#      heat       the receiver losses are nearly fixed, so taking the mirror away loses exactly its own curtain power: eta_opt x n_i / N (exact, not a share of the product).
#                 Zero while the flow is stopped: no heat is collected then, and the light only heats the bare back wall (up to gpu_06 it was paid anyway)
#      move       the mirror's own aim-point move over the n mirrors (m is their mean): a hop is charged to the mirror that hopped
#      damage     the hottest SNOUT cell cools by dT/dq x (the mirror's flux in the band next to the aperture), which lowers d by dd/dT x that cooling,
#                 dd/dT = d (E_a/R) / T^2: about 0.0024 per C at 1100 C, 0.0075 per C at 1150 C. Active at every temperature, strongest near the limit
#      exposure   with the curtain off, the back-wall damage by each mirror's share of the light through the aperture
#      penalty    split by the mirrors' flux on the hottest panel's edge; by their light through the aperture when a cavity wall tripped
#    The learner adds the credit, centered and scaled, to the shared advantage (train_ppo.py)
def local_credit(metrics, penalty = 0.0, w_move = WEIGHTS['w_move'], w_damage = WEIGHTS['w_damage'], w_exposure = WEIGHTS['w_exposure'], activation_k = WEIGHTS['activation_k'], wall_limit_c = 1200.0, **unused):
    column_rays = np.asarray(metrics['heliostat_column_rays'], dtype = float)         # (n, 5) rays of each mirror absorbed in each curtain column
    total = max(column_rays.sum(), 1.0)                                                # All curtain rays of the field
    curtain_share = column_rays.sum(axis = 1) / total                                  # n_i / N
    credit = (0.0 if metrics['curtain_off'] else metrics['optical_efficiency']) * curtain_share
    heliostat_move = np.asarray(metrics['heliostat_aim_move'])                         # (n,) each mirror's aim-point move, 0 to 1
    credit = credit - w_move * heliostat_move / len(heliostat_move)
    hot_band = np.asarray(metrics['heliostat_hot_band_kw_m2'])                          # (n, 4) each mirror's incident flux in the band next to the aperture, per panel (kW/m2)
    panel_max_c = np.asarray(metrics['snout_panel_max_c'])
    on_hottest = hot_band[:, panel_max_c.argmax()]
    cooling_c = 1e3 * metrics['snout_temperature_per_flux'] * on_hottest               # C the hottest SNOUT cell cools without this mirror
    t_max_c = metrics['snout_wall_max_c']
    damage_per_c = damage(t_max_c, wall_limit_c, activation_k) * activation_k / (t_max_c + 273.15) ** 2   # dd/dT at the hottest cell
    credit = credit - w_damage * damage_per_c * cooling_c
    if metrics['curtain_off']:
        credit = credit - w_exposure * damage(metrics['back_wall_c'], wall_limit_c, activation_k) * curtain_share   # Bare back wall: the mirrors lighting the aperture pay
    if penalty:                                                                         # The step the episode ends over temperature
        share = on_hottest / max(on_hottest.sum(), 1e-9) if panel_max_c.max() >= metrics['wall_max_c'] else curtain_share   # SNOUT tripped: those mirrors pay; a cavity wall or the bare back wall: by light into the cavity
        credit = credit - penalty * share
    return credit


#------------------------------------------------------------------------------
#------------------------------------------------------------------------------
#--- Previous reward (night_09 to night_13): r = w_optical * eta_opt + w_thermal * eta_th - w_travel * m - w_margin * p, with m = motor travel
#    (radians moved over the maximum, sun tracking included) and p = SNOUT margin, 0 below 1100 C and 1 at the limit. Weights 1, 1, 5, 0.5.
#    night_13 settled at 1107 C with the band priced flat: the agent traded 0.07 of margin for 0.09 of efficiency. Kept for reference.
#
# def score(metrics, w_optical = 1.0, w_thermal = 1.0, w_travel = 5.0, w_margin = 0.5, margin_start_c = 1100.0, wall_limit_c = 1200.0):
#     optical_efficiency = metrics['optical_efficiency']
#     thermal_efficiency = metrics['thermal_efficiency']
#     motor_travel = metrics['motor_travel']
#     snout_margin = float(np.clip((metrics['snout_wall_max_c'] - margin_start_c) / (wall_limit_c - margin_start_c), 0.0, 1.0))
#     reward = w_optical * optical_efficiency + w_thermal * thermal_efficiency - w_travel * motor_travel - w_margin * snout_margin
#     terms = dict(optical_efficiency = optical_efficiency, thermal_efficiency = thermal_efficiency, motor_travel = motor_travel, snout_margin = snout_margin)
#     return reward, terms
#
# def local_credit(metrics, penalty = 0.0, w_optical = 1.0, w_thermal = 1.0, w_travel = 5.0, w_margin = 0.5, margin_start_c = 1100.0, wall_limit_c = 1200.0, **unused):
#     column_rays = np.asarray(metrics['heliostat_column_rays'], dtype = float)
#     total = max(column_rays.sum(), 1.0)
#     curtain_share = column_rays.sum(axis = 1) / total
#     credit = (w_optical * metrics['optical_efficiency'] + w_thermal * (1.0 - metrics['thermal_efficiency'])) * curtain_share
#     heliostat_travel = np.asarray(metrics['heliostat_travel'])
#     credit = credit - w_travel * heliostat_travel / len(heliostat_travel)
#     hot_band = np.asarray(metrics['heliostat_hot_band_kw_m2'])
#     panel_max_c = np.asarray(metrics['snout_panel_max_c'])
#     on_hottest = hot_band[:, panel_max_c.argmax()]
#     cooling_c = 1e3 * metrics['snout_temperature_per_flux'] * on_hottest
#     if metrics['snout_wall_max_c'] > margin_start_c:
#         credit = credit - w_margin * cooling_c / (wall_limit_c - margin_start_c)
#     if penalty:
#         share = on_hottest / max(on_hottest.sum(), 1e-9) if panel_max_c.max() >= metrics['wall_max_c'] else curtain_share
#         credit = credit - penalty * share
#     return credit
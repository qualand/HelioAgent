import numpy as np
from functions_4_environment import build_field, receiver_axes, aim_grid, center_point, offsets_to_xyz, set_aim_xyz, trace, warm_up_snout, sun_at, hours_above, spread_by_distance, dni_at, dni_clearsky, DNI_MODEL, WEATHER_YEARS, WEATHER_YEAR_DEFAULT
from helio_kinematics import HelioKinematics
from reward import score, WEIGHTS


class AimingEnv:
    def __init__(self, dt_min = 1.0, slew_mrad_s = 1.3, nray = 1e6, episode_minutes = 120, sun_min_el = 7.0, operating_min_el = 15.0,
                 wall_limit_c = 1200.0, back_wall_limit_c = 1100.0, trace_seed = 123, weights = {}):

        #--- Plant, built once (the slow part, never repeated)
        self.field, self.PT = build_field()         # Heliostat field, receiver, SNOUT and the SolTrace scene
        self.axes = receiver_axes(self.field)       # Aperture frame: center, sideways, up
        self.n = len(self.field.heliostats)         # 218 heliostats
        self.kin = HelioKinematics(self.field, slew_mrad_s)   # Motors: where every mirror points now, slew-rate limited

        #--- Actions of one heliostat: a menu point on the aperture, or standby
        self.grid = aim_grid(self.field)            # 3 x 5 menu, 15 aim points on the aperture; action k = menu point k
        self.center_point = center_point(self.grid) # Point 7: (0, 0), the aperture center
        self.tower_top_m = 61.0                     # Top of the NSTTF tower above the ground (m); the aperture center is at 45.48 m. To confirm with Bill
        self.standby_clearance_m = 5.0              # The standby point sits this far above the tower top: the beam passes over the tower into the sky and heats nothing
        self.standby_offset = np.array([0.0, self.tower_top_m + self.standby_clearance_m - self.field.tower_height])   # (dx, dv) from the aperture center in the aperture plane: (0, 20.5 m)
        self.standby_point = len(self.grid)         # Action 15 = standby: the mirror tracks the standby point, its light is off the receiver. In the scene the rays hit nothing
                                                    # (the tower face strips stop 10 m above the aperture). The move takes 30 to 100 s at 1.3 mrad/s, within one 5 min step
        self.n_actions = len(self.grid) + 1

        #--- Step and episode
        self.dt = dt_min                            # Minutes of plant time per step
        self.nray = nray                            # Rays per trace (1e6: SNOUT maximum within ~20 C of converged on the 5 cm mesh)
        self.trace_seed = trace_seed                # SolTrace random seed; None = a new seed every trace, so ray noise differs step to step
        self.episode_minutes = episode_minutes      # Episode length (min); 120 = 2 h of regular operation
        self.morning_start_share = 0.2              # Share of training episodes that begin the day (first operating minute, from standby): 2 h out of a day of about 10 h.
                                                    # The others start at a random later time with the plant running
        self.sun_min_el = sun_min_el                # Degrees; the episode ends when the sun drops below it
        self.operating_min_el = operating_min_el    # Degrees; regular operation = sun at least this high, no startup or shutdown

        #--- Safety and reward
        self.wall_limit_c = wall_limit_c            # RSLE-57 limit (C) on the SNOUT: the plant trips above it; the SNOUT damage term is 1 there
        self.back_wall_limit_c = back_wall_limit_c  # Limit (C) on the cavity back wall, behind the running curtain and bare: the plant trips above it; the bare-wall damage term is 1 there.
                                                    # 1100 from Dec 22, the only place it is set (before, the wall shared the 1200 of the SNOUT). Behind a thin curtain, with 700 to
                                                    # 1,250 kW on it, Janna's wall is at 1100 to 1180 C: with this limit the plant cannot run on weak light, and parking part of the
                                                    # field does not help there (less light, thinner curtain, hotter wall)
        self.over_temp_stops = True                 # A wall over its limit ends the episode with the shutdown penalty (training). False: the step is marked in
                                                    # metrics['over_temp'] and the day goes on, so a whole day can be evaluated (evaluate_day)
        self.weights = {**WEIGHTS, **weights, 'wall_limit_c': wall_limit_c, 'back_wall_limit_c': back_wall_limit_c}   # Reward constants live in reward.WEIGHTS; `weights` overrides them for one experiment

        #--- Operating rule under clouds. The particle flow runs in a step when the light of that step brings the outlet to the receiver's minimum
        #    temperature (receiver_thermal.ReceiverThermal.min_outlet_c, 700 C) and stops otherwise, in the same step. Nothing looks at the DNI.
        #    After a stop the curtain takes its restart time to come back (ReceiverThermal.restart_minutes, 1 min) whatever the sun does: in the step
        #    after the stop it is off for the first minute and runs for the rest if the light is enough. An episode that begins the day has no time
        #    off pending. While the curtain is off, light through the aperture heats the bare back wall (receiver_thermal.BackWall): the damage term,
        #    the observation and back_wall_limit_c see it. Strong sun on a bare wall can only happen in that restart time (with enough light the
        #    flow runs otherwise), so that is the step where part of the field may have to park. Parking and coming back are charged like any
        #    other long aim-point move
        self.dni_history_steps = 6                  # DNI of the last steps in the observation (30 min at 5 min), oldest first: a cloud edge shows up as a trend

        #--- State: what the environment remembers between steps, filled by reset(), changed by step()
        self.day = None        # Day of the year, fixed for the episode
        self.year = None       # Weather year of the episode (measured DNI only), fixed for the episode
        self.hour = None       # Solar time; step() adds dt / 60
        self.minute = None     # Minutes since reset
        self.dni = None        # W/m2 of the current step
        self.dni_clear = None  # W/m2 the clear-sky model gives for the same minute: with the measured value, how cloudy it is
        self.dni_history = None    # The last dni_history_steps values of dni, oldest first
        self.receiver_on = None    # True when the particle flow ran in the last step: the outlet reached the receiver's minimum
        self.flow_ready = None     # True when the flow can run in the coming step if the light is enough; False only inside the time off after a stop
        self.choice = None     # One integer per heliostat: menu point 0..14 or 15 = standby
        self.standby = None    # (n,) True where the heliostat is in standby
        self.offsets = None    # (n, 2) the (dx, dv) each heliostat tracks: its menu point, or the standby offset
        self.aim_move = None   # (n,) how far each aim point moved on the aperture plane this step, in aperture diagonals, capped at 1
        self.last = None       # Metrics of the last ray trace
        return

    #--- Reset: start a new episode. The training episode is defined by the defaults: a random day of the year, a random weather year, and a start
    #    time inside regular operation hours: the first operating minute of the day for a share of the episodes (morning_start_share), a random
    #    later time for the others. start = 'by_time' follows the clock: an episode that begins the day comes in from standby with a cold SNOUT; a
    #    later one finds the plant running, every heliostat on the center and the SNOUT at steady state. 'standby' and 'center' force one of the
    #    two; 'mixed' draws one; 'spread' is the image-size rule; 'random' deals random actions.
    #    The analysis scripts pass day, year, hour_range and start explicitly. stow = True (mirrors face up) is kept for startup studies.
    def reset(self, day = None, hour_range = None, seed = None, start = 'by_time', stow = False, year = None):
        rng = np.random.default_rng(seed)
        self.day = int(rng.integers(1, 366)) if day is None else day
        self.year = (int(rng.choice(WEATHER_YEARS)) if DNI_MODEL == 'measured' else WEATHER_YEAR_DEFAULT) if year is None else year
        first, last = hours_above(self.day, self.operating_min_el)
        if hour_range is None:
            hour_range = (first, max(first, last - self.episode_minutes / 60.0))   # The episode ends before the sun gets low
            if rng.random() < self.morning_start_share:
                hour_range = (first, first)                                         # This episode begins the day
        self.hour = rng.uniform(*hour_range)
        self.minute = 0
        if start == 'by_time':
            start = 'standby' if self.hour < first + self.dt / 60.0 else 'center'   # Within the first step of the day the field is still on standby
        if start == 'mixed':
            start = 'standby' if rng.random() < 0.5 else 'center'
        if start == 'standby':
            choice = np.full(self.n, self.standby_point)
        elif start == 'center':
            choice = np.full(self.n, self.center_point)
        elif start == 'spread':
            choice = spread_by_distance(self.kin.pos, self.grid)                     # Image-size rule
        else:
            choice = rng.integers(0, self.n_actions, self.n)                         # Random actions, standby included

        #--- DNI before the episode, from the same source: the history the operator already has
        self.dni_history = np.array([self._dni_at(self.hour - k * self.dt / 60.0) for k in range(self.dni_history_steps, 0, -1)])

        self.offsets = None                                                          # No previous aim points: the first move of the episode is free
        target = self._targets(choice)

        az, el = sun_at(self.day, self.hour)
        az_t, el_t = self.kin.target_angles(target, az, el)
        if stow:
            self.kin.snap(*self.kin.stow_angles(target))   # Face up, as in heliostat.create_geometry
        else:
            self.kin.snap(az_t, el_t)                        # Already tracking their points

        self.field.back_wall.temp_k = None                                           # Back wall from ambient; Janna's value takes over as soon as the flow runs with light
        self.field.thermal.start(running = start != 'standby')                       # From standby the flow starts with the first light that is enough; otherwise the plant is already operating
        res, flux = self._trace_now(az, el, target)
        res.update(warm_up_snout(self.field, self.PT, t_aperture_c = res['aperture_eff_c'], dt_s = self.dt * 60))   # SNOUT walls at steady state under this flux: ambient from standby
        self.last = self._metrics(res, flux, el)
        self._after_trace(self.last)
        return self._obs()

    #--- Step: action -> kinematics -> ray trace -> thermal -> reward -> terminal check
    #    choice: array (n,) of ints 0..15 per heliostat (15 = standby). Returns (obs, reward, done, metrics).
    def step(self, choice):
        target = self._targets(choice)

        self.hour += self.dt / 60.0
        self.minute += self.dt
        az, el = sun_at(self.day, self.hour)

        az_t, el_t = self.kin.target_angles(target, az, el)
        self.kin.move_toward(az_t, el_t, self.dt * 60)          # Motors move toward the new targets, speed limited
        res, flux = self._trace_now(az, el, target)

        metrics = self._metrics(res, flux, el)
        self.last = metrics
        over_temp = self._over_temperature(metrics)
        done, why = self._terminal(metrics, over_temp)
        reward, terms = score(metrics, **self.weights)
        metrics.update(terms, reward = reward, why = why, over_temp = over_temp)   # The per-heliostat credit is added by gym_wrapper, which also knows the shutdown penalty
        self._after_trace(metrics)                             # The DNI just seen goes into the history
        return self._obs(), reward, done, metrics

    #--- After every trace: remember the DNI
    def _after_trace(self, metrics):
        self.dni_history = np.append(self.dni_history[1:], self.dni)

    #--- DNI of the chosen source at a solar hour of the episode's day and year
    def _dni_at(self, hour):
        return dni_at(self.day, hour, sun_at(self.day, hour)[1], self.year)

    #--- Actions -> the point each mirror tracks (global xyz). Also stores choice, standby, offsets and the aim-point move since the last step
    def _targets(self, choice):
        self.choice = np.asarray(choice, dtype = int)
        was_standby = self.standby
        self.standby = self.choice == self.standby_point
        on_menu = np.minimum(self.choice, len(self.grid) - 1)                       # Standby mirrors borrow a menu index here, replaced on the next line
        offsets = np.where(self.standby[:, None], self.standby_offset, self.grid[on_menu])
        if self.offsets is None:
            self.aim_move = np.zeros(self.n)
        else:
            self.aim_move = np.minimum(np.linalg.norm(offsets - self.offsets, axis = 1) / self.weights['move_scale_m'], 1.0)   # Euclidean distance on the aperture plane over the diagonal, capped at 1
            self.aim_move = np.where(self.standby != was_standby, self.weights['standby_move'], self.aim_move)                # A move to or from standby costs standby_move instead (gpu_03 charged it 1)
        self.offsets = offsets
        return offsets_to_xyz(self.offsets, self.axes)

    #--- Where the mirrors point now -> beam landing points -> DNI of the step -> ray trace and thermal models
    def _trace_now(self, az, el, target):
        dist = np.linalg.norm(target - self.kin.pos, axis = 1)      # Mirror to wanted point (m)
        set_aim_xyz(self.field, self.kin.aim_points(az, el, dist))
        self.dni = max(dni_at(self.day, self.hour, el, self.year), 1.0)   # Clear sky or weather file, chosen in functions_4_environment.py; 1 W/m2 floor keeps the efficiency ratio finite under clouds
        self.dni_clear = dni_clearsky(self.day, self.hour, el)
        seed = self.trace_seed if self.trace_seed is not None else int(np.random.default_rng().integers(1, 2**31 - 1))
        res, flux = trace(self.PT, self.field, az, el, nray = self.nray, dni = self.dni, dt_s = self.dt * 60, seed = seed)
        self.receiver_on = res['mass_flow'] > 0.0                          # The flow ran: the light of this step brought the outlet to the receiver's minimum
        self.flow_ready = res['flow_ready'] > 0.5
        return res, flux

    #--- Metrics of one trace, the dictionary the reward, the credit and the loggers read
    #    The optical chain comes from Bill's process_soltrace_results (copylot_to_soltrace.py): the ray trace already includes cosine, shading,
    #    blocking, mirror reflectivity, atmospheric attenuation (DELSOL3 clear day, as a reflectivity per distance group) and spillage.
    def _metrics(self, res, flux, sun_el):
        return dict(
            power_kw = res['Absorbed power (kW)'],
            peak_kw_m2 = float(flux.max()),
            optical_efficiency = res['Field efficiency (%)'] / 100.0,                   # Curtain power / (DNI x mirror area): the product of the four lines below
            cosine_shading_efficiency = res['Shadowing and cosine efficiency (%)'] / 100.0,
            blocking_efficiency = res['Blocking efficiency (%)'] / 100.0,
            reflection_attenuation_efficiency = res['Reflection and attenuation efficiency (%)'] / 100.0,
            intercept = res['Intercept efficiency (%)'] / 100.0,                        # Rays on the curtain / rays leaving the field; standby mirrors lower it
            sun_el = sun_el,
            dni_w_m2 = self.dni,
            dni_clear_w_m2 = self.dni_clear,
            year = self.year,
            receiver_on = float(self.receiver_on),                           # 1 = the particle flow ran this step
            flow_ready = float(self.flow_ready),                             # 1 = the flow can run in the coming step; 0 = that step is inside the time off after a stop
            curtain_off = res['curtain_off'],                                # Share of the step with the curtain off: 1 = flow stopped, 0.2 = the restart minute of a 5 min step, 0 = flow running
            back_wall_c = res['back_wall_max_c'],                            # Hottest back-wall cell of the step, bare or behind the curtain
            bare_wall_c = res['bare_wall_max_c'],                            # Hottest the bare back wall got while the curtain was off; nan in a step with the curtain always on
            incident_kw = res['incident_kw'],                                # Light through the aperture onto the curtain plane, flow running or not
            particle_out_c = res['particle_out_c'],
            outlet_reachable_c = res['outlet_reachable_c'],                  # Outlet the light of this step could give; under the receiver's minimum (700 C) the flow is stopped
            particle_max_c = res['particle_max_c'],
            particle_out_columns_c = res['particle_out_columns_c'],         # Outlet temperature per curtain column (Janna's 5 columns)
            aperture_c = res['aperture_eff_c'],                              # What the SNOUT sees through the aperture
            mass_flow = res['mass_flow'],                                    # kg/s the controller chose to hold 775 C
            particle_kw = res['particle_kw'],                                # Power that went into the particles
            thermal_efficiency = res['efficiency'],                          # particle_kw / curtain power, from Janna's model
            wall_max_c = res['wall_max_c'],                                  # Janna's hottest cavity wall behind the running curtain; the bare back wall in a step with no curtain
            snout_wall_max_c = res['SNOUT wall T max upper (C)'],            # max over all SNOUT cells of T + dT (dT = ray-count uncertainty of that cell): the limit, the damage term and the observation use it
            snout_wall_max_measured_c = res['SNOUT wall T max (C)'],         # max over cells of T alone, for the record
            snout_wall_max_uncertainty_c = res['SNOUT T max uncertainty (C)'],   # dT of the cell that sets snout_wall_max_c
            snout_kw = np.array([res[f'SNOUT {p} absorbed (kW)'] for p in ('top', 'bottom', 'east', 'west')]),
            snout_peak_kw_m2 = max(res[f'SNOUT {p} peak flux (kW/m^2)'] for p in ('top', 'bottom', 'east', 'west')),
            heliostat_intercept = res['heliostat_intercept'],                     # (n,) each mirror's own rays absorbed on the curtain
            heliostat_column_rays = res['heliostat_column_rays'],                 # (n, 5) its rays absorbed per curtain column
            heliostat_snout_rays = res['heliostat_snout_rays'],                   # (n, 4) its rays landing on each SNOUT panel
            heliostat_hot_band_kw_m2 = res['heliostat_hot_band_kw_m2'],           # (n, 4) its incident flux in the 10 cm band next to the aperture of each panel, where the maximum sits
            snout_panel_max_c = np.array([res[f"SNOUT {p['name']} wall T max upper (C)"] for p in self.field.snout_panels]),   # (4,) T + dT per panel, same panel order
            snout_temperature_per_flux = res['SNOUT dT/dq (K per W/m2)'],         # How much the cell behind snout_wall_max_c cools per unit of flux taken away (about 0.35 mK per W/m2)
            n_standby = int(self.standby.sum()),                                   # Heliostats in standby this step
            standby_fraction = float(self.standby.mean()),
            aim_move = float(self.aim_move.mean()),                                # 0 = no aim point moved, 1 = every aim point moved a full aperture diagonal or more
            heliostat_aim_move = self.aim_move,                                    # (n,) the same per mirror; its mean is aim_move
            motor_travel = self.kin.travel / (2 * self.n * self.kin.rate * self.dt * 60),   # 0 = nobody moved, 1 = every motor at full speed all step; logged, not rewarded
            heliostat_travel = self.kin.travel_per_mirror / (2 * self.kin.rate * self.dt * 60),   # (n,) the same per mirror
        )

    #--- Observation: clock and sun, then 3 numbers per heliostat, then the plant state
    #    Per heliostat: (dx, dv) of its menu point and a standby flag; a standby mirror shows (0, 0, 1). The policy reads this block by position (policy_network.split).
    #    Plant: power, peak flux, intercept, thermal efficiency, particle outlet, hottest back wall of the step, the four SNOUT panel maxima, the five column temperatures,
    #    then the weather block: whether the flow can run in the coming step, clear-sky DNI of the minute, and the DNI of the last steps (new features go at the end:
    #    train_ppo --init-from pads an older checkpoint with zero weights for them)
    def _obs(self):
        az, el = sun_at(self.day, self.hour)
        m = self.last
        per_mirror = np.c_[np.where(self.standby[:, None], 0.0, self.offsets), self.standby.astype(float)]   # (n, 3)
        return np.concatenate([
            [self.hour, az, el, self.dni],            # Clock, sun, DNI
            per_mirror.ravel(),                       # dx, dv, standby for every heliostat
            [m['power_kw'], m['peak_kw_m2'], m['intercept'], m['thermal_efficiency'], m['particle_out_c'], m['back_wall_c']],
            m['snout_panel_max_c'],                   # Top, bottom, east, west: which SNOUT wall is getting hot
            m['particle_out_columns_c'],              # Outlet temperature per curtain column
            [float(self.flow_ready), self.dni_clear],    # The flow can run from the start of the coming step (0 = that step begins with the restart time); what a clear sky would give now
            self.dni_history,                         # Measured DNI of the last steps, oldest first
        ]).astype(np.float32)

    #--- Which wall is over its limit in this step, '' when none: the SNOUT, the bare back wall (curtain off), or the back wall behind the running curtain
    def _over_temperature(self, m):
        if m['snout_wall_max_c'] > self.wall_limit_c:
            return 'wall_over_temp'
        if m['curtain_off'] > 0.0 and m['bare_wall_c'] > self.back_wall_limit_c:
            return 'back_wall_over_temp'
        if m['curtain_off'] < 1.0 and m['wall_max_c'] > self.back_wall_limit_c:
            return 'back_wall_over_temp_curtain_on'
        return ''

    #--- Terminal check: a wall over its limit (if over_temp_stops), sun down, or time up
    def _terminal(self, m, over_temp):
        if over_temp and self.over_temp_stops:
            return True, over_temp
        if m['sun_el'] < self.sun_min_el:
            return True, 'sun_down'
        if self.minute >= self.episode_minutes:
            return True, 'time_up'
        return False, ''


#------------------------------------------------------------------------------
#------------------------------------------------------------------------------
#--- Example: 10 steps with every heliostat on the center point, then 10 more with the 60 heliostats nearest the tower in standby
if __name__ == "__main__":
    env = AimingEnv()
    env.reset(seed = 0)
    nearest_60 = np.argsort(np.linalg.norm(env.kin.pos[:, :2], axis = 1))[:60]
    for k in range(20):
        choice = np.full(env.n, env.center_point)
        if k >= 10:
            choice[nearest_60] = env.standby_point
        obs, reward, done, m = env.step(choice)
        print(f"min {k+1:2d}  standby {m['n_standby']:3d}  DNI {m['dni_w_m2']:5.0f}  power {m['power_kw']:7.1f} kW  eta_opt {m['optical_efficiency']:.3f}  "
              f"eta_th {m['thermal_efficiency']:.3f}  Tout {m['particle_out_c']:6.1f} C  snout {m['snout_wall_max_c']:6.1f} C  reward {reward:6.3f}")
        if done:
            print('episode ended:', m['why'])
            break

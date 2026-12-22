# Wrapper around Janna falling-particle receiver model
# One call per time step: incident flux on the curtain in, particle outlet state and losses out.
# The model is steady state, so each step is solved independently.

# SolTrace traces the rays → curtain_flux() bins the hits on the curtain plane into a 25 × 25 map of incident flux in kW/m² (row 0 = top of the curtain) 
# → step() hands that map to Janna’s model as flux_profile_input 
# → her model interpolates it onto its own 21 × 5 grid and uses it as the solar flux arriving at each spot of the curtain 
# → it returns what the particles got out of it.

import numpy as np
from external.falling_particle_receiver.falling_particle_receiver import Falling_Particle_Receiver

# G3P3 settings. 
G3P3_RECEIVER = dict(
    ap_height=1.32,
    ap_aspect_ratio=1.0,
    cavity_to_ap_height_ratio=1.1,      # must match cavity['height_ratio'] in build_field
    cavity_to_ap_width_ratio=1.1,       # must match cavity['width_ratio']
    curtain_depth_from_aperture=0.5,    # must match cavity['curtain_depth']
    is_aperture_at_bottom=True,
    rec_azimuth=19.414,
    tower_height=45.48,
    Tpin=555.0 + 273.15,
    Tpout_target=775.0 + 273.15,
    is_adjust_mflow=True,               # find the particle flow that gives Tpout_target, as the plant controller does

    is_flux_absolute=True,    flux_method=2,                      # flux map given as a 2D array
    model_type=3,
    radiation_formulation=1,
    ny=21, nx=5, nyrad=20, nxrad=5,     # coarser than Janna's defaults (41, 10, 40, 10) for speed
)

class ReceiverThermal:
    def __init__(self, params=None, min_outlet_c=700.0, restart_minutes=1.0, min_power_kw=250.0):
        self.receiver = Falling_Particle_Receiver({**G3P3_RECEIVER, **(params or {})})
        self.min_outlet_c = min_outlet_c    # The particle flow runs only while the outlet reaches this temperature (C). Under it the flow is stopped for the step:
                                            # no curtain, mass_flow = 0. The controller first lowers the flow to hold Tpout_target; under about 900 kW on the curtain
                                            # it no longer can, and the outlet crosses 700 C near 650 kW. This is the only flow rule: nothing looks at the DNI
        self.restart_minutes = restart_minutes   # Time the curtain takes to come back after a stop (min), counted from the start of the step after the stop, whatever
                                            # the sun does: a sun that returns in that time lands on the bare back wall. Shorter than a step: the curtain is off for
                                            # that part of the step and runs for the rest, if the light of the step is enough for min_outlet_c.
                                            # 1 min from Dec 22; 5 = one whole training step off (up to gpu_07); 0 = no time off
        self.min_power_kw = min_power_kw    # Curtain power (kW) under which the model is not solved: the outlet would be near 560 C, far under min_outlet_c.
                                            # It saves time and decides nothing
        self.running = True                 # State: the flow ran in the last step. start() sets it when an episode begins
        self.hold_s = 0.0                   # State: time the flow still has to stay off after its last stop (s)

    #--- An episode begins. running = True: the plant is already operating. False: the field comes in from standby and the flow starts with the
    #    first light that is enough. Either way no time off is pending
    def start(self, running):
        self.running, self.hold_s = running, 0.0

    #--- The flow is stopped for the whole step: no curtain, nothing reaches the particles. outlet_reachable_c keeps the outlet the light of the step
    #    could have given. A stop (the flow ran in the last step) starts the time off; a step with the flow already stopped uses it up.
    #    flow_ready = 0 while the coming step still begins inside the time off, 1 when the flow can run from its first second if the light is enough
    def stopped(self, incident_kw, ambient_c, outlet_reachable_c, dt_s):
        inlet_c = self.receiver.Tpin - 273.15
        self.hold_s = self.restart_minutes * 60.0 if self.running else max(self.hold_s - dt_s, 0.0)
        self.running = False
        return dict(converged=False, incident_kw=incident_kw, particle_kw=0.0, thermal_kw=0.0, efficiency=0.0,
                    mass_flow=0.0, particle_out_c=inlet_c, particle_max_c=inlet_c, wall_max_c=ambient_c,
                    aperture_ir_kw=0.0, aperture_eff_c=ambient_c, outlet_reachable_c=outlet_reachable_c,
                    curtain_off_s=dt_s, flow_ready=float(self.hold_s < 1e-6),
                    particle_out_columns_c=np.full(self.receiver.nx, inlet_c))

    # curtain_flux: kW/m2, shape (n_height, n_width), row 0 = top of the curtain. dt_s: length of the step, for the time off after a stop
    def step(self, curtain_flux, ambient_c=20.0, wind_speed=0.0, wind_direction=360.0, dt_s=300.0):
        receiver = self.receiver
        flux = np.asarray(curtain_flux, dtype=float)
        incident_kw = float(flux.mean() * receiver.get_curtain_height() * receiver.get_curtain_width())
        if incident_kw < self.min_power_kw:
            return self.stopped(incident_kw, ambient_c, receiver.Tpin - 273.15, dt_s)
        receiver.flux_profile_input = flux
        receiver.Tamb = ambient_c + 273.15
        receiver.Tsky = receiver.Tamb - 20.0
        receiver.wspd = wind_speed
        receiver.wdir = wind_direction
        converged = receiver.simulate()
        results = receiver.results
        outlet_c = float(results['Tpout'] - 273.15)
        curtain_off_s = min(self.hold_s, dt_s)                   # Part of this step still inside the time off after a stop
        if outlet_c < self.min_outlet_c or curtain_off_s > dt_s - 1e-6:   # No mass flow brings the outlet to its minimum with this light, or the time off covers the whole step
            return self.stopped(incident_kw, ambient_c, outlet_c, dt_s)
        self.running, self.hold_s = True, 0.0
        on_share = 1.0 - curtain_off_s / dt_s                    # Share of the step with the curtain running; under 1 only in the step the flow comes back. The energy to the particles scales with it
        ap_area = receiver.ap_height ** 2 * receiver.ap_aspect_ratio
        ir_out_w_m2 = max(results['QIR'], 0.0) * 1e6 / ap_area + 5.6704e-8 * receiver.Tsky ** 4   # IR leaving the cavity through the aperture; QIR is net of the sky's share
        aperture_eff_c = (ir_out_w_m2 / 5.6704e-8) ** 0.25 - 273.15                                 # black body that radiates the same power: what the SNOUT sees
        return dict(converged=bool(converged),
                    incident_kw=float(results['Qinc'] * 1e3),
                    particle_kw=float(results['Qp'] * 1e3) * on_share,       # Mean over the step, as are thermal_kw and efficiency; the other values are those with the curtain running
                    thermal_kw=float(results['Qthermal'] * 1e3) * on_share,
                    efficiency=float(results['efficiency']) * on_share,
                    mass_flow=float(results['mflow']),
                    particle_out_c=outlet_c,
                    outlet_reachable_c=outlet_c,
                    curtain_off_s=curtain_off_s,
                    flow_ready=1.0,
                    particle_max_c=float(results['Tpmax'] - 273.15),
                    wall_max_c=float(results['Twmax'] - 273.15),
                    aperture_ir_kw=float(results['QIR'] * 1e3),     # net infrared out through the aperture (QIR is in MW)
                    aperture_eff_c=float(aperture_eff_c),
                    particle_out_columns_c=results['Tp'][-1, :] - 273.15)   # bottom row of the curtain grid: outlet temperature per column

SIGMA = 5.6704e-8

#--- The cavity back wall while the curtain is off: with the particle flow stopped, whatever comes through the aperture lands on the bare wall.
#    Janna's model has no empty-cavity case (the curtain thickness is mass flow over velocity, 0/0 at zero flow, and in her radiation network the
#    aperture never sees the back wall except through the curtain), so these are lumped cells on the curtain flux map with the energy balance of a
#    SNOUT cell (snout_thermal.step, no lateral conduction): rho c delta dT/dt = alpha q - eps sigma (T^4 - Ta^4) - h (T - Ta) - (T - Ta) / r_out.
#    Wall properties are Janna's cavity wall (wall_solar_absorptivity, wall_emissivity, wall_thickness, wall_k, wall_hext); only the heat capacity,
#    which a steady-state model does not have, comes from the SNOUT board. Time constant about 3 min. Behind a running curtain the wall is Janna's
#    cavity wall and this model only follows it. The limit on the wall is AimingEnv.back_wall_limit_c.
class BackWall:
    def __init__(self, board, receiver, h_still_air=5.0):
        self.absorptivity = receiver.wall_solar_absorptivity                        # Janna's cavity wall: 0.2
        self.emissivity = receiver.wall_emissivity                                  # 0.8
        self.r_out = receiver.wall_thickness / receiver.wall_k + 1.0 / receiver.wall_hext   # Conduction through the wall and loss outside (m2K/W): 0.05 / 0.2 + 1 / 10
        self.heat_capacity = board.density * board.specific_heat * receiver.wall_thickness  # J/m2/K of 1 m2 of wall, SNOUT board density and specific heat
        self.sub_step_s = board.sub_step_s
        self.h_conv = h_still_air           # Natural convection inside the cavity (W/m2/K)
        self.temp_k = None                  # Cell temperatures (K), carried between steps

    #--- One step. curtain_off_s: time from the start of the step with the curtain off (ReceiverThermal.step): the whole step while the flow is stopped,
    #    the restart time in the step the flow comes back, 0 with the flow running. For that long the bare wall takes the aperture flux; for the rest
    #    of the step it is behind the curtain at Janna's cavity wall temperature, t_cavity_c.
    #    Returns the hottest cell of the step (back_wall_max_c), the hottest the bare wall got (bare_wall_max_c, nan with no time off) and the share
    #    of the step with the curtain off (curtain_off)
    def step(self, curtain_flux, curtain_off_s, t_cavity_c, dt_s=60.0, ambient_c=20.0):
        flux = np.asarray(curtain_flux, dtype=float)
        bare_wall_max_c = float('nan')
        if curtain_off_s > 0.0:                                                     # Curtain off: the wall heats or cools under the aperture flux
            if self.temp_k is None or self.temp_k.shape != flux.shape:
                self.temp_k = np.full(flux.shape, ambient_c + 273.15)
            t_amb = ambient_c + 273.15
            absorbed = self.absorptivity * flux * 1e3                               # W/m2
            n_sub = max(int(round(curtain_off_s / self.sub_step_s)), 1)
            dt = curtain_off_s / n_sub
            temp = self.temp_k
            for _ in range(n_sub):
                loss = self.emissivity * SIGMA * (temp ** 4 - t_amb ** 4) + self.h_conv * (temp - t_amb) + (temp - t_amb) / self.r_out
                temp = temp + dt * (absorbed - loss) / self.heat_capacity
            self.temp_k = temp
            bare_wall_max_c = float(temp.max() - 273.15)                            # The flux is constant over the step, so every cell is hottest (heating) at the end of the time off
        if curtain_off_s >= dt_s:
            return dict(back_wall_max_c=bare_wall_max_c, bare_wall_max_c=bare_wall_max_c, curtain_off=1.0)
        self.temp_k = np.full(flux.shape, t_cavity_c + 273.15)                      # Curtain running for the rest of the step: the wall is at Janna's cavity wall temperature
        return dict(back_wall_max_c=float(np.nanmax([bare_wall_max_c, t_cavity_c])), bare_wall_max_c=bare_wall_max_c, curtain_off=curtain_off_s / dt_s)

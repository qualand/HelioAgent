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
    def __init__(self, params=None, min_outlet_c=700.0, restart_minutes=5.0, min_power_kw=250.0):
        self.receiver = Falling_Particle_Receiver({**G3P3_RECEIVER, **(params or {})})
        self.min_outlet_c = min_outlet_c    # The particle flow runs only while the outlet reaches this temperature (C). Under it the flow is stopped for the step:
                                            # no curtain, mass_flow = 0. The controller first lowers the flow to hold Tpout_target; under about 900 kW on the curtain
                                            # it no longer can, and the outlet crosses 700 C near 650 kW. This is the only flow rule: nothing looks at the DNI
        self.restart_minutes = restart_minutes   # Time the flow stays off after it stops (min), whatever the sun does: a sun that returns in that time lands on
                                            # the bare back wall. After it the flow runs again in the first step whose light is enough for min_outlet_c.
                                            # 5 = one training step; 0 = no time off. Assumed, to confirm with Bill
        self.min_power_kw = min_power_kw    # Curtain power (kW) under which the model is not solved: the outlet would be near 560 C, far under min_outlet_c.
                                            # It saves time and decides nothing
        self.running = True                 # State: the flow ran in the last step. start() sets it when an episode begins
        self.hold_s = 0.0                   # State: time the flow still has to stay off after its last stop (s)

    #--- An episode begins. running = True: the plant is already operating. False: the field comes in from standby and the flow starts with the
    #    first light that is enough. Either way no time off is pending
    def start(self, running):
        self.running, self.hold_s = running, 0.0

    #--- The flow is stopped: no curtain, nothing reaches the particles. outlet_reachable_c keeps the outlet the light of the step could have given.
    #    A stop (the flow ran in the last step) starts the time off; a step with the flow already stopped uses it up.
    #    flow_ready = 0 while the coming step is still inside the time off, 1 when the flow can run in it if the light is enough
    def stopped(self, incident_kw, ambient_c, outlet_reachable_c, dt_s):
        inlet_c = self.receiver.Tpin - 273.15
        self.hold_s = self.restart_minutes * 60.0 if self.running else max(self.hold_s - dt_s, 0.0)
        self.running = False
        return dict(converged=False, incident_kw=incident_kw, particle_kw=0.0, thermal_kw=0.0, efficiency=0.0,
                    mass_flow=0.0, particle_out_c=inlet_c, particle_max_c=inlet_c, wall_max_c=ambient_c,
                    aperture_ir_kw=0.0, aperture_eff_c=ambient_c, outlet_reachable_c=outlet_reachable_c,
                    flow_ready=float(self.hold_s < 1e-6),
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
        if outlet_c < self.min_outlet_c or self.hold_s > 1e-6:   # No mass flow brings the outlet to its minimum with this light, or the flow is inside its time off after a stop
            return self.stopped(incident_kw, ambient_c, outlet_c, dt_s)
        self.running = True
        ap_area = receiver.ap_height ** 2 * receiver.ap_aspect_ratio
        ir_out_w_m2 = max(results['QIR'], 0.0) * 1e6 / ap_area + 5.6704e-8 * receiver.Tsky ** 4   # IR leaving the cavity through the aperture; QIR is net of the sky's share
        aperture_eff_c = (ir_out_w_m2 / 5.6704e-8) ** 0.25 - 273.15                                 # black body that radiates the same power: what the SNOUT sees
        return dict(converged=bool(converged),
                    incident_kw=float(results['Qinc'] * 1e3),
                    particle_kw=float(results['Qp'] * 1e3),
                    thermal_kw=float(results['Qthermal'] * 1e3),
                    efficiency=float(results['efficiency']),
                    mass_flow=float(results['mflow']),
                    particle_out_c=outlet_c,
                    outlet_reachable_c=outlet_c,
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
#    cavity wall and this model only follows it.
class BackWall:
    def __init__(self, board, receiver, h_still_air=5.0):
        self.absorptivity = receiver.wall_solar_absorptivity                        # Janna's cavity wall: 0.2
        self.emissivity = receiver.wall_emissivity                                  # 0.8
        self.r_out = receiver.wall_thickness / receiver.wall_k + 1.0 / receiver.wall_hext   # Conduction through the wall and loss outside (m2K/W): 0.05 / 0.2 + 1 / 10
        self.heat_capacity = board.density * board.specific_heat * receiver.wall_thickness  # J/m2/K of 1 m2 of wall, SNOUT board density and specific heat
        self.sub_step_s = board.sub_step_s
        self.h_conv = h_still_air           # Natural convection inside the cavity (W/m2/K)
        self.temp_k = None                  # Cell temperatures (K), carried between steps

    #--- curtain_on: the flow runs. t_cavity_c: Janna's wall temperature when she solved the step, None when she did not (flow on but too little light):
    #    the wall then cools behind the curtain from where it was. With the curtain off it takes the aperture flux
    def step(self, curtain_flux, curtain_on, t_cavity_c, dt_s=60.0, ambient_c=20.0):
        flux = np.asarray(curtain_flux, dtype=float)
        if curtain_on and t_cavity_c is not None:                                   # Protected by the curtain: the wall is at Janna's cavity wall temperature
            self.temp_k = np.full(flux.shape, t_cavity_c + 273.15)
            return dict(back_wall_max_c=float(t_cavity_c), curtain_off=0.0)
        if self.temp_k is None or self.temp_k.shape != flux.shape:
            self.temp_k = np.full(flux.shape, ambient_c + 273.15)
        t_amb = ambient_c + 273.15
        absorbed = 0.0 if curtain_on else self.absorptivity * flux * 1e3            # W/m2; behind a curtain with no light the wall only cools
        n_sub = max(int(round(dt_s / self.sub_step_s)), 1)
        dt = dt_s / n_sub
        temp = self.temp_k
        for _ in range(n_sub):
            loss = self.emissivity * SIGMA * (temp ** 4 - t_amb ** 4) + self.h_conv * (temp - t_amb) + (temp - t_amb) / self.r_out
            temp = temp + dt * (absorbed - loss) / self.heat_capacity
        self.temp_k = temp
        return dict(back_wall_max_c=float(temp.max() - 273.15), curtain_off=0.0 if curtain_on else 1.0)
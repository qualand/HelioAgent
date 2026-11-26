import time
import numpy as np
import soltrace_api
from solar_field import simulate_soltrace
from functions_4_environment import build_field, receiver_axes, aim_grid, spread_by_distance, set_aims_discrete, sun_at, dni_clearsky, trace, warm_up_snout

DAY = 172                                # Day of the year, near the June solstice
HOUR = 12.0                              # Solar time, 12.0 is noon
NRAY = 1e6                               # Ray hits per trace, the training setting
N_TRACES = 3                             # Repeated traces for the timing; the first one includes the warm up of the engine

#--- Build the plant and aim it: near mirrors to the edges of the aperture, far mirrors to the center
print('runner', soltrace_api.RUNNER, 'installed', soltrace_api.installed_runners())
start = time.perf_counter()
field, PT = build_field()
n_elements = sum(len(stage.elements) for stage in PT.stages)
print('build_field %.1f s: %d heliostats, %d elements in %d stages' % (time.perf_counter() - start, len(field.heliostats), n_elements, len(PT.stages)))
axes = receiver_axes(field)
grid = aim_grid(field)
set_aims_discrete(field, spread_by_distance(field.positions, grid), grid, axes)
sun_az, sun_el = sun_at(DAY, HOUR)
dni = dni_clearsky(DAY, HOUR, sun_el)
print('sun azimuth %.1f, elevation %.1f, dni %.0f W/m2' % (sun_az, sun_el, dni))

#--- Full step as the environment does it: point the mirrors, trace, ray accounting, curtain flux, receiver and SNOUT thermal
times = []
for i in range(N_TRACES):
    start = time.perf_counter()
    res, flux = trace(PT, field, sun_az, sun_el, nray = NRAY, dni = dni, seed = 123 + i)
    times.append(time.perf_counter() - start)
    print('step %d: %.2f s, %d ray rows, %.1f kW absorbed' % (i + 1, times[-1], len(PT.raydata), res['Absorbed power (kW)']))
print('seconds per step after the first: %.2f' % np.mean(times[1:]))

#--- The trace alone, same scene, nothing else
start = time.perf_counter()
simulate_soltrace(PT, dni = dni, nray = NRAY, seed = 7)
print('trace alone: %.2f s' % (time.perf_counter() - start))

#--- Results of the last full step
for key in ['Absorbed power (kW)', 'Field efficiency (%)', 'Shadowing and cosine efficiency (%)', 'Blocking efficiency (%)',
            'Reflection and attenuation efficiency (%)', 'Intercept efficiency (%)', 'Absorption efficiency (%)', 'Max flux (kW/m^2)']:
    print('%-45s %10.2f' % (key, res[key]))
print('%-45s %10.2f' % ('peak flux on curtain map (kW/m2)', flux.max()))

#--- SNOUT walls at steady state under this flux
steady = warm_up_snout(field, PT, res['aperture_eff_c'])
for key in ['SNOUT wall T max (C)', 'SNOUT T max uncertainty (C)', 'SNOUT wall T max upper (C)']:
    print('%-45s %10.2f' % (key, steady[key]))

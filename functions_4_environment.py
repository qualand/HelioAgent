import numpy as np
import pandas as pd
from solar_field import HeliostatField, simulate_soltrace, process_soltrace_results
from soltrace_api import Point
from snout_soltrace import snout_results, panel_power_map
from snout_thermal import SnoutThermal
from receiver_soltrace import curtain_flux
from receiver_thermal import ReceiverThermal, BackWall
from util import sun_position, meinel_clearsky

#--- Site: G3P3 at the NSTTF, Albuquerque
LATITUDE = 34.96                         # Degrees north
LONGITUDE = -106.51                      # Degrees east
ALTITUDE_KM = 1.62                       # Altitude (km), for the clear-sky model
STANDARD_MERIDIAN = -105.0               # Mountain Standard Time (UTC-7); NSRDB files are in standard time, no daylight saving

#--- DNI source: choose here, nothing else asks
DNI_MODEL = 'measured'                   # 'clearsky' (Meinel model) or 'measured' (NSRDB 5-minute files, real clouds)
WEATHER_YEARS = (2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025)   # Only for 'measured': a training episode draws one of these years at random (AimingEnv.reset)
WEATHER_YEAR_DEFAULT = 2021              # The year used when a script asks for none; 2021 is closest to the 8-year mean annual DNI
WEATHER_FILE = 'NSRDB_alburquerque_weather/850562_35.08_-106.65_{year}.csv'   # NSRDB GOES 5-minute, PSM v4, nsrdb.nlr.gov data viewer


#--- Build the plant once: real NSTTF heliostat layout and measured facet canting, SolTrace scene, receiver and SNOUT thermal models
#    Returns the field object (list of heliostats) and PT (the SolTrace scene)
def build_field():
    field = HeliostatField()                                                                          # Aperture, SNOUT, cavity and heliostat numbers are its defaults
    coords = pd.read_csv('nsttf_data/coordinates.csv', header = None, names = ['X', 'Y', 'Z'], encoding = 'utf-8-sig')
    names = pd.read_csv('nsttf_data/ids.csv', header = None)[0].str.lstrip('*')
    field.set_layout(coords['X'].values + 40.0, coords['Y'].values - 8.5, coords['Z'].values)   # Tower at the origin
    tables = [np.genfromtxt('nsttf_data/canting/' + name + '_Off_Axis_Canting_Details_TowerTop_Target.csv', delimiter = ',', skip_header = 1) for name in names]
    field.facet_data = [np.c_[t[:, 1], t[:, 2], t[:, 3] + 0.1778, t[:, 6:9]] for t in tables]       # Measured facet origins and canting normals
    PT = field.set_up_soltrace()
    field.thermal = ReceiverThermal()                                                                 # Janna's receiver model with the mass flow controller
    field.snout_thermal = SnoutThermal(field, field.snout, field.snout_panels)                        # SNOUT walls, mesh defined there
    field.back_wall = BackWall(field.snout_thermal, field.thermal.receiver)                           # Cavity back wall while the curtain is off: Janna's wall properties
    facet_ids = [facet.id for h in field.heliostats for facet in h.get_elements()]
    field.facet_owner = np.full(max(facet_ids) + 2, -1, dtype = int)                                  # SolTrace element id + 1 -> heliostat index
    for index, h in enumerate(field.heliostats):
        for facet in h.get_elements():
            field.facet_owner[facet.id + 1] = index
    return field, PT


#--- Aperture frame in global coordinates (x east, y north, z up): center, sideways unit vector, up unit vector
#    An aim offset (dx, dv) in m is center + dx * u_h + dv * u_v; both vectors lie in the aperture plane
def receiver_axes(field):
    az = np.radians(field.aperture_azimuth)
    el = np.radians(field.aperture_elevation)
    center = np.array([0.0, 0.0, field.tower_height])
    u_h = np.array([np.cos(az), - np.sin(az), 0.0])
    u_v = np.array([-np.sin(el) * np.sin(az), -np.sin(el) * np.cos(az), np.cos(el)])
    return center, u_h, u_v


#--- Aim points: (dx, dv) offsets on the aperture -> global xyz, written into every heliostat
def set_aims(field, offsets, axes):
    center, u_h, u_v = axes
    for h, (dx, dv) in zip(field.heliostats, offsets):
        h.aim_point = Point(*(center + dx * u_h + dv * u_v))

def offsets_to_xyz(offsets, axes):
    center, u_h, u_v = axes
    o = np.asarray(offsets, dtype = float)
    return center + o[:, [0]] * u_h + o[:, [1]] * u_v                   # center + dx sideways + dv up

def set_aim_xyz(field, xyz):
    for h, p in zip(field.heliostats, xyz):
        h.aim_point = Point(*p)                                         # update_geometry() reads it on the next trace()


#--- Aim-point menu: a 3 x 5 grid on the aperture, `margin` inside its edges, point k = row * n_cols + col
def aim_grid(field, n_cols = 3, n_rows = 5, margin = 0.15):
    W, H = field.aperture_width, field.aperture_height              # 1.32 m x 1.32 m aperture
    xs = np.linspace(-W / 2 + margin, W / 2 - margin, n_cols)       # Left to right
    vs = np.linspace(-H / 2 + margin, H / 2 - margin, n_rows)       # Bottom to top
    return np.array([(x, v) for v in vs for x in xs])

def center_point(grid):
    return int(np.argmin(np.linalg.norm(grid, axis = 1)))           # The menu point closest to the aperture center (point 7)

#--- Image-size rule: near mirrors (small images) take the outer points, far mirrors (big images) the center
def outer_to_center(grid):
    return np.argsort(-np.linalg.norm(grid, axis = 1), kind = 'stable')   # Menu points from the farthest from the center to the center

def spread_by_distance(positions, grid):
    distance = np.linalg.norm(positions[:, :2], axis = 1)
    rank = np.argsort(np.argsort(distance))                         # 0 = nearest to the tower
    group = rank * len(grid) // len(distance)                       # Equal-size groups, near to far
    return outer_to_center(grid)[group]

def set_aims_discrete(field, choice, grid, axes):
    offsets = grid[np.asarray(choice, dtype = int)]                 # Menu point per heliostat -> offsets on the aperture
    set_aims(field, offsets, axes)
    return offsets


#--- Each heliostat's share of the trace, from the same rays: intercept, rays absorbed per curtain column, rays on each SNOUT panel
#    reward.local_credit turns the counts into per-heliostat credit. A blocked ray that reflects twice is credited to its last mirror (rare).
def heliostat_rays(PT, field, n_columns = 5, hot_band_m = 0.10):
    rays = PT.raydata
    n = len(field.heliostats)
    in_field = rays['stage'].to_numpy() == 1
    element = rays['element'].to_numpy()
    number = rays['number'].to_numpy()
    reflected = in_field & (element > 0)                                                   # Rays that left a mirror
    ray_owner = np.full(number.max() + 1, -1, dtype = int)
    ray_owner[number[reflected]] = field.facet_owner[element[reflected]]                  # Ray number -> heliostat index
    n_reflected = np.maximum(np.bincount(ray_owner[ray_owner >= 0], minlength = n), 1)
    curtain = field.curtain
    on_curtain = (rays['stage'].to_numpy() == curtain['element'].stage_id + 1) & (element == -(curtain['element'].id + 1))   # Absorbed on the curtain
    owners = ray_owner[number[on_curtain]]
    hits = rays.loc[on_curtain, ['loc_x', 'loc_y', 'loc_z']].to_numpy()[owners >= 0]
    sideways = (hits - curtain['center']) @ curtain['unit_sideways']
    column = np.clip(((sideways + curtain['width'] / 2) / curtain['width'] * n_columns).astype(int), 0, n_columns - 1)   # Curtain column of Janna's grid
    counts = np.bincount(owners[owners >= 0] * n_columns + column, minlength = n * n_columns).reshape(n, n_columns)
    snout = np.zeros((n, len(field.snout_panels)), dtype = int)
    hot_band = np.zeros((n, len(field.snout_panels)))
    for ip, panel in enumerate(field.snout_panels):
        on_panel = (rays['stage'].to_numpy() == panel['element'].stage_id + 1) & (np.abs(element) == panel['element'].id + 1)   # Incident, absorbed or reflected
        panel_owners = ray_owner[number[on_panel]]
        known = panel_owners >= 0
        snout[:, ip] = np.bincount(panel_owners[known], minlength = n)
        grid_xy = panel['grid_xy']
        y_edge = grid_xy[:, 1].min()                                                                                    # The aperture edge in the panel's grid frame
        edge_length = np.ptp(grid_xy[np.isclose(grid_xy[:, 1], y_edge), 0])
        hit_xy = (rays.loc[on_panel, ['loc_x', 'loc_y', 'loc_z']].to_numpy() - panel['centroid']) @ panel['grid_axes'].T   # Hit points in the grid frame, y from the aperture edge toward the front
        near_edge = known & (hit_xy[:, 1] - y_edge < hot_band_m)                                                        # The band where the SNOUT maximum always sits
        hot_band[:, ip] = np.bincount(panel_owners[near_edge], minlength = n) * PT.powerperray / (edge_length * hot_band_m) / 1e3   # Each mirror's incident flux there (kW/m2)
    return dict(heliostat_intercept = counts.sum(axis = 1) / n_reflected, heliostat_column_rays = counts, heliostat_snout_rays = snout, heliostat_hot_band_kw_m2 = hot_band)


#--- Ray trace: one sun position in, flux and temperatures out. No decisions here.
#    The receiver stops its own flow when the outlet stays under its minimum, and takes its restart time to bring it back (ReceiverThermal.min_outlet_c,
#    restart_minutes). While the curtain is off (curtain_off_s: the whole step, or the restart time at its start) the light through the aperture
#    (incident_kw) lands on the bare back wall; in a step with no curtain at all the receiver returns zeros and the bare wall replaces Janna's wall_max_c
def trace(PT, field, sun_az, sun_el, nray = 1e5, dni = 950, dt_s = 60.0, seed = 123):
    for h in field.heliostats:
        h.update_geometry(PT, sun_az, sun_el, verify = False)            # Point every mirror at its aim point (no facet self-check, no .stinput file: slow)
    simulate_soltrace(PT, dni = dni, nray = nray, seed = seed, nthreads = 1)
    res = process_soltrace_results(PT, field.field_area)                   # Power and efficiencies from the ray counts
    res.update(heliostat_rays(PT, field))

    if field.snout is not None:
        res.update(snout_results(PT, field.snout_panels))                  # Absorbed power per SNOUT panel

    flux = curtain_flux(PT, field.curtain, n_height = 25, n_width = 25)   # 25 x 25 flux map on the curtain (kW/m2)
    res.update(field.thermal.step(flux, dt_s = dt_s))                      # Receiver: particle temperatures, mass flow, walls; zeros while the flow is stopped or coming back
    res.update(field.back_wall.step(flux, res['curtain_off_s'], t_cavity_c = res['wall_max_c'], dt_s = dt_s))   # While the curtain is off the back wall takes the aperture flux; behind the curtain it is Janna's wall
    if res['curtain_off'] >= 1.0:
        res['wall_max_c'] = res['back_wall_max_c']                         # No curtain in the whole step: the hottest cavity wall is the bare back wall as followed here

    if field.snout is not None:
        res.update(field.snout_thermal.step(snout_power_maps(PT, field), t_aperture_c = res['aperture_eff_c'], dt_s = dt_s, power_per_ray = PT.powerperray))   # SNOUT walls one step on; the cavity seen through the aperture radiates Janna's QIR
    return res, flux

#--- Incident ray power per bin on each SNOUT panel (W), binned on the thermal model's own mesh
def snout_power_maps(PT, field):
    return [panel_power_map(PT, panel, x_edges, y_edges) for panel, (x_edges, y_edges) in zip(field.snout_panels, field.snout_thermal.panel_edges)]

#--- March the SNOUT walls to steady state under the flux of the last trace (normal operation starts hot)
def warm_up_snout(field, PT, t_aperture_c, dt_s = 60.0, max_minutes = 240, tol_c = 0.5):
    power_maps = snout_power_maps(PT, field)
    field.snout_thermal.reset()
    previous_c = -1.0
    for _ in range(max_minutes):
        result = field.snout_thermal.step(power_maps, t_aperture_c = t_aperture_c, dt_s = dt_s, power_per_ray = PT.powerperray)
        if abs(result['SNOUT wall T max (C)'] - previous_c) < tol_c:
            break
        previous_c = result['SNOUT wall T max (C)']
    return result


#--- Sun: the environment keeps a solar-time clock (12.00 = sun highest) and a day of the year
def sun_at(day, hour):
    return sun_position(LATITUDE, day, hour)

#--- First and last solar hour with the sun at least min_el degrees up (same declination as util.sun_position)
def hours_above(day, min_el):
    declination = np.arcsin(0.39795 * np.cos(np.radians(0.98563 * (day - 173))))
    latitude = np.radians(LATITUDE)
    cos_hour_angle = (np.sin(np.radians(min_el)) - np.sin(declination) * np.sin(latitude)) / (np.cos(declination) * np.cos(latitude))
    half_day = np.degrees(np.arccos(np.clip(cos_hour_angle, -1.0, 1.0))) / 15.0
    return 12.0 - half_day, 12.0 + half_day


#--- DNI, clear sky: Meinel model (the year is accepted and ignored, so both sources have the same call)
def dni_clearsky(day, hour, sun_el, year = None):
    return meinel_clearsky(day, np.radians(90.0 - sun_el), ALTITUDE_KM)

#--- DNI, measured: NSRDB 5-minute file. Its clock is local standard time; solar time = standard time + 4 min per degree of longitude from the meridian + equation of time
def equation_of_time_min(day):
    B = 2 * np.pi * (day - 1) / 365
    return 229.18 * (0.000075 + 0.001868 * np.cos(B) - 0.032077 * np.sin(B) - 0.014615 * np.cos(2 * B) - 0.04089 * np.sin(2 * B))

def solar_to_standard_hour(day, solar_hour):
    return solar_hour - (4 * (LONGITUDE - STANDARD_MERIDIAN) + equation_of_time_min(day)) / 60

_weather = {}
def load_weather(year = WEATHER_YEAR_DEFAULT):
    if year not in _weather:                                                                             # Read the file once
        table = pd.read_csv(WEATHER_FILE.format(year = year), skiprows = 2)                              # 2 metadata rows, then Year, Month, Day, Hour, Minute, Temperature, DNI, ...
        day_of_year = pd.to_datetime(dict(year = 2001, month = table.Month, day = table.Day)).dt.dayofyear   # 365-day calendar: NSRDB drops Feb 29, also in leap years
        table['minute_of_year'] = (day_of_year - 1) * 1440 + table.Hour * 60 + table.Minute
        _weather[year] = table
    return _weather[year]

def dni_measured(day, hour, sun_el, year = None):
    if sun_el <= 0:
        return 0.0
    table = load_weather(WEATHER_YEAR_DEFAULT if year is None else year)
    minute_of_year = (day - 1) * 1440 + 60 * solar_to_standard_hour(day, hour)
    return float(np.interp(minute_of_year, table['minute_of_year'].to_numpy(), table['DNI'].to_numpy(dtype = float)))

if DNI_MODEL not in ('clearsky', 'measured'):
    raise ValueError(f"DNI_MODEL = '{DNI_MODEL}', choose 'clearsky' or 'measured'")
dni_at = dni_measured if DNI_MODEL == 'measured' else dni_clearsky                               # (day, solar hour, sun_el, year) -> W/m2; the environment calls this
DNI_LABEL = 'measured DNI' if DNI_MODEL == 'measured' else 'clear-sky DNI'                        # For plot titles
DNI_TAG = 'measured' if DNI_MODEL == 'measured' else 'clearsky'                                   # For output file names


#------------------------------------------------------------------------------
#------------------------------------------------------------------------------
#--- Example: the same sun with two aimings, all on the center point and dealt around the menu
if __name__ == "__main__":
    field, PT = build_field()
    axes = receiver_axes(field)
    grid = aim_grid(field)
    n = len(field.heliostats)

    print("aim menu, k: (dx,dv) in meters")
    for k, (dx, dv) in enumerate(grid):
        print(f"  {k:2d}: ({dx:5.2f}, {dv:5.2f})")

    az, el = sun_at(172, 9.0)

    set_aims_discrete(field, np.full(n, center_point(grid)), grid, axes)          # A: every mirror on the center point
    res_A, flux_A = trace(PT, field, az, el)

    set_aims_discrete(field, np.arange(n) % len(grid), grid, axes)                 # B: mirrors dealt around all 15 points in turn
    res_B, flux_B = trace(PT, field, az, el)

    for key in ['Absorbed power (kW)', 'Intercept efficiency (%)']:
        print(f"{key:28s}  A: {res_A[key]:10.2f}   B: {res_B[key]:10.2f}")
    print(f"{'peak flux on curtain (kW/m2)':28s}  A: {flux_A.max():10.2f}   B: {flux_B.max():10.2f}")

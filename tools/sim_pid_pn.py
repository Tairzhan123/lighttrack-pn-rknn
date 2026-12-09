#!/usr/bin/env python3
"""6-DOF + frequency-domain PID & Proportional Navigation simulator for QUAD_X_615_SIYI_N7.

Uses verified SysID plant transfer functions (log_6 Pitch, log_7 Roll, log_8 Yaw with rotor
inertia lead zero tau_z), motor lag, filtered/raw delays, thrust/battery limits, nonlinear
aerodynamic drag, and the exact LightTrack ProportionalNavigationLaw + DroneController math.

Pure Python 3.9+ (stdlib only — no numpy/scipy required).
"""

import argparse
import cmath
import json
import math
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


DEFAULT_PROFILE = {
    "vehicle_name": "QUAD_X_615_SIYI_N7",
    "firmware": "ArduCopter 4.7.2",
    "mass_kg": 2.27,
    "arm_x_m": 0.2172,
    "arm_y_m": 0.2178,
    "wheelbase_diag_m": 0.6151,
    "Ixx_kgm2": 0.0507,
    "Iyy_kgm2": 0.0565,
    "Izz_kgm2": 0.0980,
    "T_max_full_25_2V_N": 65.9,
    "T_max_mid_22_0V_N": 57.1,
    "hover_throttle": 0.3173,
    "thst_expo": 0.68,
    "c_tau_m": 0.0243,
    "plant_sysid": {
        "B_roll_rad_s2": 141.7,
        "B_pitch_rad_s2": 126.7,
        "B_yaw_aero_rad_s2": 8.17,
        "B_yaw_hf_rad_s2": 42.3,
        "tau_z_yaw_s": 0.3457,
        "tau_motor_roll_s": 0.0562,
        "tau_motor_pitch_s": 0.0554,
        "tau_motor_yaw_s": 0.0667,
        "tau_motor_nom_s": 0.056,
        "Td_raw_s": 0.008,
        "Td_filtered_s": 0.020,
        "Td_roll_filtered_s": 0.0195,
        "Td_pitch_filtered_s": 0.0210,
        "Td_yaw_filtered_s": 0.0195,
        "K_thrust_da_z_du": 25.145,
        "tau_thrust_s": 0.0793,
        "Td_thrust_raw_s": 0.0031,
        "Td_thrust_imu_s": 0.0111,
    },
}


# ---------------------------------------------------------------------------
# 1. Frequency-domain Bode & stability-margin analysis (ArduCopter AC_PID)
# ---------------------------------------------------------------------------

def lpf1(s: complex, cutoff_hz: float) -> complex:
    if cutoff_hz <= 0.0:
        return 1.0 + 0.0j
    wc = 2.0 * math.pi * cutoff_hz
    return 1.0 / (1.0 + s / wc)


def plant_tf(s: complex, B: float, tau_m: float, td: float, tau_z: float = 0.0) -> complex:
    """Identified rate plant G(s) = B * (tau_z*s + 1) / (s * (tau_m*s + 1)) * exp(-s*Td)."""
    num = B * (tau_z * s + 1.0)
    den = s * (tau_m * s + 1.0)
    return (num / den) * cmath.exp(-s * td)


def pid_tf(s: complex, kp: float, ki: float, kd: float, flte_hz: float = 0.0, fltd_hz: float = 0.0) -> complex:
    """ArduCopter AC_PID rate controller transfer function (error -> actuator out)."""
    fe = lpf1(s, flte_hz)
    fd = lpf1(s, fltd_hz)
    return fe * (kp + ki / s + kd * s * fd)


def analyze_axis_bode(
    *,
    name: str,
    B: float,
    tau_m: float,
    td: float,
    kp: float,
    ki: float,
    kd: float,
    flte_hz: float = 0.0,
    fltd_hz: float = 0.0,
    fltt_hz: float = 0.0,
    tau_z: float = 0.0,
    f_min: float = 0.05,
    f_max: float = 30.0,
    n_pts: int = 1200,
):
    """Compute GM, PM, crossover frequencies, closed-loop peak |T|, and -3 dB bandwidth."""
    freqs = [f_min * ((f_max / f_min) ** (i / (n_pts - 1))) for i in range(n_pts)]
    mags = []
    phases_deg = []
    t_mags_db = []
    t_phases_deg = []

    prev_phase = None
    unwrapped_offset = 0.0

    for f in freqs:
        w = 2.0 * math.pi * f
        s = 1j * w
        L = pid_tf(s, kp, ki, kd, flte_hz=flte_hz, fltd_hz=fltd_hz) * plant_tf(s, B, tau_m, td, tau_z=tau_z)
        mag = abs(L)
        ph = math.degrees(cmath.phase(L))
        if prev_phase is not None:
            while ph - prev_phase > 180.0:
                ph -= 360.0
            while ph - prev_phase < -180.0:
                ph += 360.0
            # Track continuous unwrapped phase
        else:
            if ph > 0.0:
                ph -= 360.0
        prev_phase = ph
        mags.append(mag)
        phases_deg.append(ph)

        T = lpf1(s, fltt_hz) * (L / (1.0 + L))
        t_db = 20.0 * math.log10(max(1e-12, abs(T)))
        t_mags_db.append(t_db)
        t_phases_deg.append(math.degrees(cmath.phase(T)))

    # Gain crossover: |L| crosses 1 downward -> Phase Margin
    pm_deg = float("inf")
    f_gc = float("nan")
    for i in range(1, n_pts):
        if mags[i - 1] >= 1.0 and mags[i] < 1.0:
            frac = (1.0 - mags[i - 1]) / (mags[i] - mags[i - 1])
            f_gc = freqs[i - 1] + frac * (freqs[i] - freqs[i - 1])
            ph_gc = phases_deg[i - 1] + frac * (phases_deg[i] - phases_deg[i - 1])
            pm_deg = 180.0 + ph_gc
            break

    # Phase crossover: phase crosses -180 deg downward -> Gain Margin
    gm_db = float("inf")
    f_pc = float("nan")
    for i in range(1, n_pts):
        if phases_deg[i - 1] >= -180.0 and phases_deg[i] < -180.0:
            frac = (-180.0 - phases_deg[i - 1]) / (phases_deg[i] - phases_deg[i - 1])
            f_pc = freqs[i - 1] + frac * (freqs[i] - freqs[i - 1])
            mag_pc = mags[i - 1] + frac * (mags[i] - mags[i - 1])
            gm_db = -20.0 * math.log10(max(1e-12, mag_pc))
            break

    # Closed-loop peak |T| (above 0.2 Hz) and -3 dB bandwidth
    peak_db = -1e9
    peak_hz = 0.0
    for f, db in zip(freqs, t_mags_db):
        if f >= 0.2 and db > peak_db:
            peak_db = db
            peak_hz = f

    bw_3db = float("nan")
    for i in range(1, n_pts):
        if freqs[i] >= max(0.3, f_gc * 0.5 if math.isfinite(f_gc) else 0.5):
            if t_mags_db[i - 1] >= -3.0 and t_mags_db[i] < -3.0:
                frac = (-3.0 - t_mags_db[i - 1]) / (t_mags_db[i] - t_mags_db[i - 1])
                bw_3db = freqs[i - 1] + frac * (freqs[i] - freqs[i - 1])
                break

    return {
        "axis": name,
        "kp": kp,
        "ki": ki,
        "kd": kd,
        "flte_hz": flte_hz,
        "fltd_hz": fltd_hz,
        "fltt_hz": fltt_hz,
        "pm_deg": round(pm_deg, 2),
        "f_gc_hz": round(f_gc, 3) if math.isfinite(f_gc) else None,
        "gm_db": round(gm_db, 2) if math.isfinite(gm_db) else None,
        "f_pc_hz": round(f_pc, 3) if math.isfinite(f_pc) else None,
        "peak_T_db": round(peak_db, 2),
        "peak_T_hz": round(peak_hz, 2),
        "bw_3db_hz": round(bw_3db, 2) if math.isfinite(bw_3db) else None,
    }


# ---------------------------------------------------------------------------
# 2. 6-DOF Closed-Loop Quadcopter + Attitude PID + Vision Delay + PN Sim
# ---------------------------------------------------------------------------

def _wrap(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _body_to_ned_thrust_vec(roll: float, pitch: float, yaw: float):
    """Direction of body -Z thrust vector in NED (thrust pushes along body up = -Z_b).

    Convention matching ArduPilot & controller.py:
    - +pitch (nose up) -> backward acceleration (-X_body)
    - -pitch (nose down) -> forward acceleration (+X_body)
    - +roll (right wing down) -> rightward acceleration (+Y_body)
    - NED z points DOWN; thrust pushes UP (-z in NED when level).
    """
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    # R_ned_from_body * [0, 0, -1]^T = - third column of R(yaw)*R(pitch)*R(roll)
    # Third column of R_z(yaw)R_y(pitch)R_x(roll):
    #   [ cy*sp*cr + sy*sr,
    #     sy*sp*cr - cy*sr,
    #     cp*cr ]
    # With -Z_b (upward thrust):
    fx = -(cy * sp * cr + sy * sr)
    fy = -(sy * sp * cr - cy * sr)
    fz = -(cp * cr)
    return fx, fy, fz


class DelayLine:
    """Fixed discrete delay line for actuator/filter/vision transport delays."""

    def __init__(self, steps: int, init_val):
        self.steps = max(0, int(steps))
        self.buf = [init_val] * (self.steps + 1)
        self.idx = 0

    def push_pop(self, val):
        if self.steps == 0:
            return val
        out = self.buf[self.idx]
        self.buf[self.idx] = val
        self.idx = (self.idx + 1) % len(self.buf)
        return out


class RateAxisPlant:
    """Discrete 400 Hz rate-loop + attitude outer P-loop matching SysID plant."""

    def __init__(
        self,
        *,
        dt: float,
        B: float,
        tau_m: float,
        td_s: float,
        kp: float,
        ki: float,
        kd: float,
        flte_hz: float = 0.0,
        fltd_hz: float = 0.0,
        ang_p: float = 4.5,
        tau_z: float = 0.0,
        max_rate: float = 4.0,
    ):
        self.dt = dt
        self.B = B
        self.tau_m = tau_m
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.ang_p = ang_p
        self.tau_z = tau_z
        self.max_rate = max_rate

        self.alpha_e = 1.0 if flte_hz <= 0.0 else (dt / (dt + 1.0 / (2.0 * math.pi * flte_hz)))
        self.alpha_d = 1.0 if fltd_hz <= 0.0 else (dt / (dt + 1.0 / (2.0 * math.pi * fltd_hz)))
        self.delay = DelayLine(round(td_s / dt), 0.0)

        self.angle = 0.0
        self.rate = 0.0
        self.motor_u = 0.0
        self.err_filt = 0.0
        self.prev_err_filt = 0.0
        self.d_filt = 0.0
        self.integrator = 0.0

    def step(self, target_angle: float, *, wrap_angle: bool = False):
        err_ang = _wrap(target_angle - self.angle) if wrap_angle else (target_angle - self.angle)
        target_rate = _clamp(self.ang_p * err_ang, -self.max_rate, self.max_rate)

        err_rate = target_rate - self.rate
        self.err_filt += self.alpha_e * (err_rate - self.err_filt)
        d_raw = (self.err_filt - self.prev_err_filt) / self.dt
        self.prev_err_filt = self.err_filt
        self.d_filt += self.alpha_d * (d_raw - self.d_filt)

        self.integrator = _clamp(self.integrator + self.ki * self.err_filt * self.dt, -0.5, 0.5)
        u_cmd = _clamp(self.kp * self.err_filt + self.integrator + self.kd * self.d_filt, -1.0, 1.0)

        u_del = self.delay.push_pop(u_cmd)
        # First-order motor lag with optional lead zero (tau_z*s + 1)/(tau_m*s + 1)
        # State x satisfies tau_m * dx/dt + x = u_del; output = x + tau_z * dx/dt
        dx = (u_del - self.motor_u) / max(1e-4, self.tau_m)
        self.motor_u += dx * self.dt
        accel = self.B * (self.motor_u + self.tau_z * dx)

        self.rate += accel * self.dt
        self.angle += self.rate * self.dt
        if wrap_angle:
            self.angle = _wrap(self.angle)
        return self.angle, self.rate


def run_intercept_sim(
    *,
    profile: dict,
    pn_params: dict,
    ctrl_params: dict,
    pid_params: dict,
    scenario: str = "maneuvering",
    battery_mode: str = "mid",
    vision_fps: float = 30.0,
    vision_delay_s: float = 0.025,
    drag_kd_over_m: float = 0.020,
    max_time_s: float = 15.0,
):
    """Run closed-loop 6-DOF 3D intercept with SysID vehicle dynamics, vision lag, and PN."""
    dt = 0.0025  # 400 Hz FCU inner loop
    g = 9.81
    mass = profile["mass_kg"]
    hover_thr = profile["hover_throttle"]
    t_max_n = profile["T_max_mid_22_0V_N"] if battery_mode == "mid" else profile["T_max_full_25_2V_N"]
    # Max effective linearized throttle before physical motor saturation at current battery voltage
    u_sat = t_max_n / (mass * g / hover_thr)
    ps = profile["plant_sysid"]

    roll_axis = RateAxisPlant(
        dt=dt,
        B=ps["B_roll_rad_s2"],
        tau_m=ps["tau_motor_roll_s"],
        td_s=ps.get("Td_roll_filtered_s", ps["Td_filtered_s"]),
        kp=pid_params["roll_p"],
        ki=pid_params["roll_i"],
        kd=pid_params["roll_d"],
        fltd_hz=pid_params.get("roll_fltd", 20.0),
        ang_p=pid_params.get("ang_rp_p", 4.5),
    )
    pitch_axis = RateAxisPlant(
        dt=dt,
        B=ps["B_pitch_rad_s2"],
        tau_m=ps["tau_motor_pitch_s"],
        td_s=ps.get("Td_pitch_filtered_s", ps["Td_filtered_s"]),
        kp=pid_params["pitch_p"],
        ki=pid_params["pitch_i"],
        kd=pid_params["pitch_d"],
        fltd_hz=pid_params.get("pitch_fltd", 20.0),
        ang_p=pid_params.get("ang_rp_p", 4.5),
    )
    yaw_axis = RateAxisPlant(
        dt=dt,
        B=ps["B_yaw_aero_rad_s2"],
        tau_m=ps["tau_motor_yaw_s"],
        td_s=ps.get("Td_yaw_filtered_s", ps["Td_filtered_s"]),
        kp=pid_params["yaw_p"],
        ki=pid_params["yaw_i"],
        kd=pid_params.get("yaw_d", 0.0),
        flte_hz=pid_params.get("yaw_flte", 2.5),
        ang_p=pid_params.get("ang_yaw_p", 4.5),
        tau_z=ps["tau_z_yaw_s"],
    )

    # Thrust actuator lag (identified tau_thrust_s = 79.3 ms from log_11 SID_AXIS=13, fallback tau_motor_nom_s)
    td_thr = ps.get("Td_thrust_raw_s", ps["Td_raw_s"])
    thr_delay = DelayLine(round(td_thr / dt), hover_thr)
    thr_state = hover_thr
    tau_thr = ps.get("tau_thrust_s", ps["tau_motor_nom_s"])
    k_thr_real = ps.get("K_thrust_da_z_du", g / hover_thr)

    # Initial drone & target geometry in NED (x=North, y=East, z=Down; altitude = -z)
    p = [0.0, 0.0, -25.0]
    v = [4.0, 0.0, 0.0]

    if scenario == "stationary":
        pt = [45.0, 6.0, -22.0]
        vt = [0.0, 0.0, 0.0]
        at_fn = lambda t: (0.0, 0.0, 0.0)
    elif scenario == "crossing":
        pt = [50.0, -12.0, -20.0]
        vt = [0.0, 6.0, -1.0]
        at_fn = lambda t: (0.0, 0.0, 0.0)
    elif scenario == "maneuvering":
        pt = [55.0, 8.0, -22.0]
        vt = [2.0, 4.5, -0.8]
        # Lateral + vertical sinusoidal weave (~2.5 m/s^2 lateral maneuver)
        at_fn = lambda t: (0.0, 2.5 * math.cos(1.1 * t), 1.2 * math.sin(0.9 * t))
    elif scenario == "diving":
        pt = [45.0, -6.0, -32.0]
        vt = [3.0, 3.0, 2.5]
        at_fn = lambda t: (0.0, -1.5 * math.sin(0.8 * t), 0.0)
    else:
        raise ValueError(f"Unknown scenario: {scenario}")

    # Controller state (matches controller.py / flight_controller.cpp)
    atc_angle_max_rad = math.radians(ctrl_params.get("atc_angle_max_deg", 45.0))
    tilt_limit_rad = math.radians(ctrl_params.get("tilt_limit_deg", 45.0))
    max_roll_rate = ctrl_params.get("max_roll_rate", 3.5)
    max_pitch_rate = ctrl_params.get("max_pitch_rate", 3.0)
    max_yaw_rate = ctrl_params.get("max_yaw_rate", 2.0)
    min_thrust_coeff = ctrl_params.get("min_thrust_coeff", 0.15)
    max_thrust = ctrl_params.get("max_thrust", 0.90)
    roll_tau_s = ctrl_params.get("roll_smooth_tau_s", 0.036)
    pitch_tau_s = ctrl_params.get("pitch_smooth_tau_s", 0.093)
    yaw_tau_s = ctrl_params.get("yaw_smooth_tau_s", 0.048)

    n_lat = pn_params["n_lat"]
    n_vert = pn_params["n_vert"]
    base_accel = pn_params["base_acceleration"]
    sprint_accel = pn_params["sprint_acceleration"]
    drag_comp_k = pn_params["drag_coeff"]
    max_a_lon_rate = pn_params.get("max_a_lon_rate", 25.0)
    max_a_z_rate = pn_params.get("max_a_z_rate", 15.0)
    max_a_lat = pn_params.get("max_a_lat", 12.0)
    min_a_z = pn_params.get("min_a_z", -6.5)
    max_a_z = pn_params.get("max_a_z", 10.0)
    max_a_lon = pn_params.get("max_a_lon", 10.0)

    cmd_roll = 0.0
    cmd_pitch = 0.0
    cmd_yaw = 0.0
    cmd_thr = hover_thr
    smoothed_a_lon = 0.0
    smoothed_a_z = 0.0
    last_pn_t = None

    # Vision delay buffer
    vis_steps = max(1, round((1.0 / vision_fps) / dt))
    vis_delay = DelayLine(round(vision_delay_s / dt), None)

    min_dist = 1e9
    hit_time = None
    max_tilt_seen_deg = 0.0
    max_speed_seen = 0.0
    sat_steps = 0
    total_steps = int(max_time_s / dt)
    roll_osc_energy = 0.0

    for k in range(total_steps):
        t = k * dt
        # Target kinematics
        ax_t, ay_t, az_t = at_fn(t)
        vt[0] += ax_t * dt
        vt[1] += ay_t * dt
        vt[2] += az_t * dt
        pt[0] += vt[0] * dt
        pt[1] += vt[1] * dt
        pt[2] += vt[2] * dt

        # True relative state
        rx, ry, rz = pt[0] - p[0], pt[1] - p[1], pt[2] - p[2]
        vx_r, vy_r, vz_r = vt[0] - v[0], vt[1] - v[1], vt[2] - v[2]
        dist = math.sqrt(rx * rx + ry * ry + rz * rz)
        if dist < min_dist:
            min_dist = dist
        if dist < 0.75:
            hit_time = t
            break

        # True inertial LOS angles & rates
        r_xy = max(0.5, math.hypot(rx, ry))
        r2 = max(0.25, rx * rx + ry * ry + rz * rz)
        los_yaw = math.atan2(ry, rx)
        # Pitch UP is positive in guidance_law.py (-rz is up)
        los_pitch = math.atan2(-rz, r_xy)
        lambda_dot_yaw = (rx * vy_r - ry * vx_r) / (r_xy * r_xy)
        # d/dt atan2(-rz, r_xy)
        dr_xy = (rx * vx_r + ry * vy_r) / r_xy
        lambda_dot_pitch = (r_xy * (-vz_r) - (-rz) * dr_xy) / r2
        # Closing velocity Vc = -(r . v_rel) / |r|
        vc_true = max(2.0, -(rx * vx_r + ry * vy_r + rz * vz_r) / max(0.5, dist))
        t_go_est = _clamp(dist / vc_true, 0.1, 99.0)

        obs = vis_delay.push_pop((los_yaw, lambda_dot_yaw, lambda_dot_pitch, vc_true, t_go_est))

        # Vision + PN + Controller update at vision_fps
        if k % vis_steps == 0 and obs is not None:
            o_los_yaw, o_ld_yaw, o_ld_pitch, o_vc, o_tgo = obs
            dt_loop = (1.0 / vision_fps) if last_pn_t is None else max(0.001, t - last_pn_t)

            a_lat = _clamp(n_lat * o_vc * o_ld_yaw, -max_a_lat, max_a_lat)
            raw_a_z = n_vert * o_vc * o_ld_pitch
            drag_comp = drag_comp_k * (o_vc ** 2)
            target_a_lon = (sprint_accel if o_tgo < 2.0 else base_accel) + drag_comp

            if last_pn_t is not None:
                dz = raw_a_z - smoothed_a_z
                mdz = max_a_z_rate * dt_loop
                smoothed_a_z += math.copysign(mdz, dz) if abs(dz) > mdz else dz

                dl = target_a_lon - smoothed_a_lon
                mdl = max_a_lon_rate * dt_loop
                smoothed_a_lon += math.copysign(mdl, dl) if abs(dl) > mdl else dl
            else:
                smoothed_a_z = raw_a_z
                smoothed_a_lon = target_a_lon
            last_pn_t = t

            a_z = _clamp(smoothed_a_z, min_a_z, max_a_z)
            smoothed_a_z = a_z
            smoothed_a_lon = _clamp(smoothed_a_lon, 0.5, max_a_lon)

            effective_g = max(3.0, g + a_z)
            t_roll = math.atan2(a_lat, effective_g)
            t_pitch = math.atan2(-smoothed_a_lon, effective_g)

            # Combined tilt vector clamping so total tilt <= tilt_limit_rad
            tilt_norm = math.hypot(t_roll, t_pitch)
            if tilt_norm > tilt_limit_rad and tilt_norm > 1e-9:
                scale = tilt_limit_rad / tilt_norm
                t_roll *= scale
                t_pitch *= scale

            # dt-invariant exponential smoothing
            a_r = 1.0 - math.exp(-dt_loop / max(1e-4, roll_tau_s))
            a_p = 1.0 - math.exp(-dt_loop / max(1e-4, pitch_tau_s))
            a_y = 1.0 - math.exp(-dt_loop / max(1e-4, yaw_tau_s))

            cand_roll = cmd_roll + a_r * (t_roll - cmd_roll)
            cand_pitch = cmd_pitch + a_p * (t_pitch - cmd_pitch)

            d_r = _clamp(cand_roll - cmd_roll, -max_roll_rate * dt_loop, max_roll_rate * dt_loop)
            d_p = _clamp(cand_pitch - cmd_pitch, -max_pitch_rate * dt_loop, max_pitch_rate * dt_loop)
            cmd_roll += d_r
            cmd_pitch += d_p

            yaw_err = _wrap(o_los_yaw - cmd_yaw)
            d_y = _clamp(a_y * yaw_err, -max_yaw_rate * dt_loop, max_yaw_rate * dt_loop)
            cmd_yaw = _wrap(cmd_yaw + d_y)

            min_thr = max(0.05, hover_thr - min_thrust_coeff)
            cos_tilt = max(0.15, math.cos(cmd_roll) * math.cos(cmd_pitch))
            k_ctrl = ctrl_params.get("thrust_gain_da_z_du")
            if k_ctrl is not None and k_ctrl > 0.0:
                v_thr = hover_thr + (effective_g - g) / k_ctrl
            else:
                v_thr = (effective_g / g) * hover_thr
            cmd_thr = _clamp(v_thr / cos_tilt, min_thr, max_thrust)

        # ArduPilot ATC_ANGLE_MAX clamp on attitude setpoint
        sp_roll, sp_pitch = cmd_roll, cmd_pitch
        sp_norm = math.hypot(sp_roll, sp_pitch)
        if sp_norm > atc_angle_max_rad:
            sp_roll *= atc_angle_max_rad / sp_norm
            sp_pitch *= atc_angle_max_rad / sp_norm

        roll, roll_rate = roll_axis.step(sp_roll)
        pitch, _ = pitch_axis.step(sp_pitch)
        yaw, _ = yaw_axis.step(cmd_yaw, wrap_angle=True)
        roll_osc_energy += (roll_rate * roll_rate) * dt

        # Thrust dynamics with battery ceiling
        u_thr_del = thr_delay.push_pop(cmd_thr)
        if u_thr_del >= u_sat:
            sat_steps += 1
        u_eff = min(u_thr_del, u_sat)
        thr_state += ((u_eff - thr_state) / tau_thr) * dt
        thrust_accel = max(0.0, g + k_thr_real * (thr_state - hover_thr))

        tx, ty, tz = _body_to_ned_thrust_vec(roll, pitch, yaw)
        spd = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
        if spd > max_speed_seen:
            max_speed_seen = spd
        tilt_deg = math.degrees(math.acos(_clamp(math.cos(roll) * math.cos(pitch), -1.0, 1.0)))
        if tilt_deg > max_tilt_seen_deg:
            max_tilt_seen_deg = tilt_deg

        # Nonlinear quadratic aerodynamic drag: a_drag = -(k_d / m) * |v| * v
        drag_x = -drag_kd_over_m * spd * v[0]
        drag_y = -drag_kd_over_m * spd * v[1]
        drag_z = -drag_kd_over_m * spd * v[2]

        ax = thrust_accel * tx + drag_x
        ay = thrust_accel * ty + drag_y
        az = thrust_accel * tz + g + drag_z

        v[0] += ax * dt
        v[1] += ay * dt
        v[2] += az * dt
        p[0] += v[0] * dt
        p[1] += v[1] * dt
        p[2] += v[2] * dt

    return {
        "scenario": scenario,
        "battery": battery_mode,
        "hit": hit_time is not None,
        "hit_time_s": round(hit_time, 2) if hit_time is not None else None,
        "miss_distance_m": round(min_dist, 3),
        "max_tilt_deg": round(max_tilt_seen_deg, 1),
        "max_speed_m_s": round(max_speed_seen, 2),
        "thrust_sat_pct": round(100.0 * sat_steps / max(1, k + 1), 1),
        "roll_rate_rms": round(math.sqrt(roll_osc_energy / max(dt, (k + 1) * dt)), 3),
    }


def run_full_study(profile: dict):
    ps = profile["plant_sysid"]

    print("=== 1. BODE VERIFICATION (ArduPilot Rate Loops vs SysID Plants) ===")
    bode_cases = [
        # Baseline from log_8 (Yaw) to verify model match
        dict(name="Yaw_baseline_log8", B=ps["B_yaw_aero_rad_s2"], tau_m=ps["tau_motor_yaw_s"],
             td=ps.get("Td_yaw_filtered_s", 0.0195), tau_z=ps["tau_z_yaw_s"],
             kp=0.55, ki=0.06, kd=0.0, flte_hz=2.0, fltt_hz=13.5),
        # Tuned Yaw (Section 4.2)
        dict(name="Yaw_tuned", B=ps["B_yaw_aero_rad_s2"], tau_m=ps["tau_motor_yaw_s"],
             td=ps.get("Td_yaw_filtered_s", 0.0195), tau_z=ps["tau_z_yaw_s"],
             kp=0.68, ki=0.10, kd=0.0, flte_hz=2.8, fltt_hz=13.5),
        # Roll baseline (~41.5 deg PM) vs Tuned (target PM >= 50 deg, |T| <= 1.5 dB)
        dict(name="Roll_before_est", B=ps["B_roll_rad_s2"], tau_m=ps["tau_motor_roll_s"],
             td=ps.get("Td_roll_filtered_s", 0.0195), kp=0.20, ki=0.20, kd=0.0045, fltd_hz=20.0, fltt_hz=20.0),
        dict(name="Roll_tuned_0.155", B=ps["B_roll_rad_s2"], tau_m=ps["tau_motor_roll_s"],
             td=ps.get("Td_roll_filtered_s", 0.0195), kp=0.155, ki=0.155, kd=0.0055, fltd_hz=20.0, fltt_hz=20.0),
        # Pitch baseline (~42.4 deg PM) vs Tuned (target PM >= 50 deg, |T| <= 1.5 dB)
        dict(name="Pitch_before_est", B=ps["B_pitch_rad_s2"], tau_m=ps["tau_motor_pitch_s"],
             td=ps.get("Td_pitch_filtered_s", 0.0210), kp=0.22, ki=0.22, kd=0.0050, fltd_hz=20.0, fltt_hz=20.0),
        dict(name="Pitch_tuned_0.170", B=ps["B_pitch_rad_s2"], tau_m=ps["tau_motor_pitch_s"],
             td=ps.get("Td_pitch_filtered_s", 0.0210), kp=0.170, ki=0.170, kd=0.0065, fltd_hz=20.0, fltt_hz=20.0),
    ]
    bode_results = []
    for case in bode_cases:
        res = analyze_axis_bode(**case)
        bode_results.append(res)
        print(
            f"  {res['axis']:20s} | P={res['kp']:.3f} I={res['ki']:.3f} D={res['kd']:.4f} "
            f"| PM={res['pm_deg']:5.1f} deg @ {res['f_gc_hz']} Hz "
            f"| GM={res['gm_db']:4.1f} dB @ {res['f_pc_hz']} Hz "
            f"| peak |T|={res['peak_T_db']:+5.2f} dB | BW={res['bw_3db_hz']} Hz"
        )

    ap = profile.get("ardupilot_recommended", {})
    tuned_pid = {
        "roll_p": ap.get("ATC_RAT_RLL_P", 0.155),
        "roll_i": ap.get("ATC_RAT_RLL_I", 0.155),
        "roll_d": ap.get("ATC_RAT_RLL_D", 0.0055),
        "roll_fltd": ap.get("ATC_RAT_RLL_FLTD", 20.0),
        "pitch_p": ap.get("ATC_RAT_PIT_P", 0.170),
        "pitch_i": ap.get("ATC_RAT_PIT_I", 0.170),
        "pitch_d": ap.get("ATC_RAT_PIT_D", 0.0065),
        "pitch_fltd": ap.get("ATC_RAT_PIT_FLTD", 20.0),
        "yaw_p": ap.get("ATC_RAT_YAW_P", 0.68),
        "yaw_i": ap.get("ATC_RAT_YAW_I", 0.10),
        "yaw_d": ap.get("ATC_RAT_YAW_D", 0.0),
        "yaw_flte": ap.get("ATC_RAT_YAW_FLTE", 2.8),
        "ang_rp_p": 4.5,
        "ang_yaw_p": 4.5,
    }

    print("\n=== 2. 6-DOF PN INTERCEPT SWEEP (ATC_ANGLE_MAX=30 vs 45, PN Gains) ===")
    configs = [
        (
            "Old defaults (30 deg FCU clamp, N_lat=1.5)",
            {"n_lat": 1.5, "n_vert": 2.5, "base_acceleration": 2.5, "sprint_acceleration": 6.0, "drag_coeff": 0.015},
            {"atc_angle_max_deg": 30.0, "tilt_limit_deg": 48.7, "max_thrust": 0.95},
        ),
        (
            "Old PN + 45 deg FCU (N_lat=1.5, N_vert=2.5)",
            {"n_lat": 1.5, "n_vert": 2.5, "base_acceleration": 2.5, "sprint_acceleration": 6.0, "drag_coeff": 0.015},
            {"atc_angle_max_deg": 45.0, "tilt_limit_deg": 45.0, "max_thrust": 0.90},
        ),
        (
            "Tuned PN A (N_lat=2.5, N_vert=2.8, 45 deg)",
            {"n_lat": 2.5, "n_vert": 2.8, "base_acceleration": 2.8, "sprint_acceleration": 5.5, "drag_coeff": 0.020},
            {"atc_angle_max_deg": 45.0, "tilt_limit_deg": 45.0, "max_thrust": 0.88},
        ),
        (
            "Tuned PN B (N_lat=3.0, N_vert=3.0, 45 deg)",
            {"n_lat": 3.0, "n_vert": 3.0, "base_acceleration": 3.0, "sprint_acceleration": 5.5, "drag_coeff": 0.020},
            {"atc_angle_max_deg": 45.0, "tilt_limit_deg": 45.0, "max_thrust": 0.88},
        ),
        (
            "Aggressive PN C (N_lat=3.8, N_vert=3.5, 45 deg)",
            {"n_lat": 3.8, "n_vert": 3.5, "base_acceleration": 3.5, "sprint_acceleration": 6.5, "drag_coeff": 0.020},
            {"atc_angle_max_deg": 45.0, "tilt_limit_deg": 45.0, "max_thrust": 0.90},
        ),
    ]

    sim_summary = []
    for label, pn_p, ctrl_p in configs:
        print(f"\n  [{label}]")
        for sc in ("stationary", "crossing", "maneuvering", "diving"):
            r = run_intercept_sim(
                profile=profile,
                pn_params=pn_p,
                ctrl_params=ctrl_p,
                pid_params=tuned_pid,
                scenario=sc,
                battery_mode="mid",
                vision_fps=30.0,
                vision_delay_s=0.025,
            )
            sim_summary.append((label, r))
            print(
                f"    {sc:12s} | hit={str(r['hit']):5s} t={str(r['hit_time_s']):5s}s "
                f"| miss={r['miss_distance_m']:5.3f}m | max_tilt={r['max_tilt_deg']:4.1f}deg "
                f"| vmax={r['max_speed_m_s']:5.2f}m/s | sat={r['thrust_sat_pct']:4.1f}% "
                f"| roll_rms={r['roll_rate_rms']:.3f}"
            )

    return {"bode": bode_results, "sim": sim_summary}


def main(argv=None):
    parser = argparse.ArgumentParser(description="6-DOF PID + PN simulator for QUAD_X_615_SIYI_N7")
    parser.add_argument("--profile", type=Path, help="Optional path to vehicle JSON profile")
    parser.add_argument("--json-out", type=Path, help="Optional JSON report output path")
    args = parser.parse_args(argv)

    profile = DEFAULT_PROFILE
    if args.profile is not None:
        profile = json.loads(args.profile.read_text(encoding="utf-8"))

    report = run_full_study(profile)
    if args.json_out is not None:
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Tests for QUAD_X_615_SIYI_N7 SysID profile, PN/controller tuning, 6-DOF sim, and log analyzers."""

import asyncio
import csv
import json
import math
from pathlib import Path
import tempfile
import time
import unittest

from lighttrack_control.algorithms.guidance_law import ProportionalNavigationLaw
from lighttrack_control.algorithms.tracking.recovery_policy import compute_peak_separation
from lighttrack_control.application.controller import DroneController
from lighttrack_control.application.state_manager import StatesHandler
from lighttrack_control.config import AppConfig, PnGuidanceConfig, VehicleControllerConfig
from lighttrack_control.domain.events import Event, Track2ControlPayload
from lighttrack_control.domain.states import SystemState
from lighttrack_control.infrastructure.event_bus import EventBus

from tools import analyze_drag_runs, analyze_thrust_sysid, sim_pid_pn


REPO_ROOT = Path(__file__).resolve().parent.parent
VEHICLE_PROFILE = REPO_ROOT / "configs" / "vehicle_quad_x_615_siyi_n7.json"


class VehicleProfileAndControllerTests(unittest.TestCase):
    def test_runtime_configs_load_quad_x_615_profile(self):
        for cfg_name in ("runtime.example.json", "runtime.rk3588.json", "runtime.rk3576.json"):
            cfg = AppConfig.load(REPO_ROOT / "configs" / cfg_name)
            self.assertEqual(Path(cfg.vehicle_profile), VEHICLE_PROFILE.resolve())
            self.assertAlmostEqual(cfg.controller.hover_throttle, 0.305, places=4)
            self.assertAlmostEqual(cfg.controller.thrust_gain_da_z_du, 25.145, places=3)
            self.assertAlmostEqual(cfg.controller.thst_expo, 0.68, places=3)
            self.assertAlmostEqual(cfg.controller.tilt_limit_deg, 45.0, places=2)
            self.assertAlmostEqual(cfg.controller.camera_pitch_deg, 0.0, places=2)
            self.assertTrue(cfg.controller.fov_pitch_guard_enabled)
            self.assertAlmostEqual(cfg.controller.max_thrust, 0.88, places=2)
            self.assertAlmostEqual(cfg.pn_guidance.n_lat, 3.0, places=2)
            self.assertAlmostEqual(cfg.pn_guidance.n_vert, 3.0, places=2)
            self.assertAlmostEqual(cfg.pn_guidance.drag_coeff, 0.0179, places=4)

    def test_inline_override_beats_vehicle_profile(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = root / "runtime.json"
            cfg_path.write_text(json.dumps({
                "vehicle_profile": str(VEHICLE_PROFILE),
                "pn_guidance": {"n_lat": 2.6, "drag_coeff": 0.024},
                "controller": {"tilt_limit_deg": 40.0, "thrust_gain_da_z_du": 28.5},
            }), encoding="utf-8")
            cfg = AppConfig.load(cfg_path)
            self.assertAlmostEqual(cfg.pn_guidance.n_lat, 2.6)
            self.assertAlmostEqual(cfg.pn_guidance.n_vert, 3.0)  # inherited from profile
            self.assertAlmostEqual(cfg.pn_guidance.drag_coeff, 0.024)
            self.assertAlmostEqual(cfg.controller.tilt_limit_deg, 40.0)
            self.assertAlmostEqual(cfg.controller.thrust_gain_da_z_du, 28.5)
            self.assertAlmostEqual(cfg.controller.hover_throttle, 0.305)

    def test_controller_vector_tilt_clamp_and_calibrated_thrust_gain(self):
        class _FakeSync:
            epoch = 1

        class _FakeMav:
            synchronizer = _FakeSync()

            def __init__(self):
                self.sent = []

            def guid_options_confirmed(self, expected):
                return expected == 8

            def send_attitude_target_n(self, q, mask, r, p, y, thr):
                self.sent.append((q, mask, thr))

        async def scenario():
            bus = EventBus()
            mav = _FakeMav()
            ctrl_cfg = VehicleControllerConfig(
                hover_throttle=0.3377,
                tilt_limit_deg=45.0,
                max_roll_rate=50.0,
                max_pitch_rate=50.0,
                roll_smooth_tau_s=0.001,
                pitch_smooth_tau_s=0.001,
                max_thrust=0.88,
                thrust_gain_da_z_du=29.0,
            )
            ctrl = DroneController(mav, bus, static_debug=False, controller_config=ctrl_cfg)
            ctrl.controller_ready = True
            t0 = time.monotonic() - 0.1
            await ctrl.on_state_changed(Event(t0, SystemState.COORDINATE))

            # Huge simultaneous lateral + longitudinal accel -> vector tilt must stay <= 45 deg
            t1 = time.monotonic() - 0.05
            ctrl.last_loop_time = t1 - 0.1
            await ctrl.run_controller(Event(t1, {
                "vis_timestamp": t1,
                "drone_yaw": 0.0,
                "drone_roll": 0.0,
                "a_lat": 15.0,
                "smoothed_a_lon": 15.0,
                "a_z": 4.0,
                "cx": 640.0,
                "cy": 360.0,
                "t_go": 3.0,
                "timing": {"clock_epoch": 1},
            }))
            await bus.close()

            self.assertEqual(len(mav.sent), 1)
            combined_norm = math.hypot(ctrl.current_roll_rad, ctrl.current_pitch_rad)
            self.assertLessEqual(combined_norm, math.radians(45.0) + 1e-3)
            _q, _m, thr = mav.sent[0]
            self.assertLessEqual(thr, 0.88 + 1e-6)
            self.assertGreater(thr, 0.3377)

        asyncio.run(scenario())

    def test_fov_pitch_guard_keeps_target_inside_zero_tilt_camera(self):
        class _FakeSync:
            epoch = 1

        class _FakeMav:
            synchronizer = _FakeSync()

            def __init__(self):
                self.sent = []

            def guid_options_confirmed(self, expected):
                return expected == 8

            def send_attitude_target_n(self, q, mask, r, p, y, thr):
                self.sent.append((q, mask, thr))

        async def scenario():
            bus = EventBus()
            mav = _FakeMav()
            ctrl_cfg = VehicleControllerConfig(
                hover_throttle=0.305,
                tilt_limit_deg=45.0,
                max_roll_rate=50.0,
                max_pitch_rate=50.0,
                roll_smooth_tau_s=0.001,
                pitch_smooth_tau_s=0.001,
                camera_pitch_deg=0.0,
                fov_pitch_guard_enabled=True,
                fov_top_margin_px=48.0,
            )
            ctrl = DroneController(mav, bus, static_debug=False, controller_config=ctrl_cfg)
            ctrl.controller_ready = True
            t0 = time.monotonic() - 0.1
            await ctrl.on_state_changed(Event(t0, SystemState.COORDINATE))

            # Level target (-2 deg below horizon) + huge a_lon=10 -> without guard pitch=-45 deg,
            # WITH guard on 0-deg camera (fy=1005, cy=360) pitch must stay above ~ -19 deg!
            t1 = time.monotonic() - 0.05
            ctrl.last_loop_time = t1 - 0.1
            await ctrl.run_controller(Event(t1, {
                "vis_timestamp": t1,
                "drone_yaw": 0.0,
                "drone_pitch": 0.0,
                "drone_roll": 0.0,
                "measured_pitch_rel": math.radians(-2.0),
                "target_height": 60.0,
                "a_lat": 0.0,
                "smoothed_a_lon": 10.0,
                "a_z": 0.0,
                "cx": 640.0,
                "cy": 395.0,
                "cam_fx": 1005.0,
                "cam_fy": 1005.0,
                "cam_cx": 640.0,
                "cam_cy": 360.0,
                "t_go": 10.0,
                "timing": {"clock_epoch": 1},
            }))
            pitch_level_deg = math.degrees(ctrl.current_pitch_rad)
            self.assertGreater(pitch_level_deg, -20.0)
            self.assertLess(pitch_level_deg, -14.0)

            # Steep dive target (-20 deg below horizon) -> guard opens up to ~ -35 deg
            t2 = time.monotonic()
            ctrl.last_loop_time = t2 - 0.1
            await ctrl.run_controller(Event(t2, {
                "vis_timestamp": t2,
                "drone_yaw": 0.0,
                "drone_pitch": math.radians(-20.0),
                "drone_roll": 0.0,
                "measured_pitch_rel": 0.0,
                "target_height": 60.0,
                "a_lat": 0.0,
                "smoothed_a_lon": 10.0,
                "a_z": 0.0,
                "cx": 640.0,
                "cy": 360.0,
                "cam_fx": 1005.0,
                "cam_fy": 1005.0,
                "cam_cx": 640.0,
                "cam_cy": 360.0,
                "t_go": 5.0,
                "timing": {"clock_epoch": 1},
            }))
            pitch_dive_deg = math.degrees(ctrl.current_pitch_rad)
            self.assertLess(pitch_dive_deg, -30.0)
            await bus.close()

        asyncio.run(scenario())

    def test_state_manager_hysteresis_and_wide_target_peak_separation(self):
        # Wide target plateau (9x5 cells around (8,8)) must not self-reject with adaptive radii
        score_map = [[0.02] * 16 for _ in range(16)]
        for r in range(6, 11):
            for c in range(4, 13):
                score_map[r][c] = 0.96
        score_map[8][8] = 0.998
        sep_narrow, _, _ = compute_peak_separation(score_map, 8, 8, exclude_radius=2)
        sep_wide, _, _ = compute_peak_separation(score_map, 8, 8, exclude_radius_r=3, exclude_radius_c=5)
        self.assertLess(sep_narrow, 0.05)
        self.assertGreater(sep_wide, 0.90)

        # StateManager keeps COORDINATE on partial edge boxes & brief glitches, drops after streak
        async def scenario():
            bus = EventBus()
            sm = StatesHandler(bus, stable_frame_threshold=2, max_unready_frames=3)
            sm.current_state = SystemState.COORDINATE
            sm.is_tracking_active = True
            t = 10.0
            sm._tracking_started_at = 0.0
            sm._recovery_started_at = 0.0

            # Partial edge box with valid measurement must NOT abort COORDINATE
            partial_state = {
                "target_pos": (640.0, 25.0),
                "target_sz": (100.0, 60.0),
                "cls_score": 0.95,
                "tracking_health": {
                    "status": "partial",
                    "reason": "box_at_edge",
                    "measurement_valid": True,
                    "scale_valid": False,
                    "control_ready": False,
                    "requires_reselection": False,
                },
            }
            for i in range(6):
                await sm.on_frame_tracked(Track2ControlPayload(t + i * 0.05, None, partial_state, {}))
            self.assertEqual(sm.current_state, SystemState.COORDINATE)

            # 2 rejected frames survive hysteresis; 3rd drops to FLIGHT
            bad_state = {
                "target_pos": (640.0, 360.0),
                "target_sz": (100.0, 60.0),
                "cls_score": 0.2,
                "tracking_health": {
                    "status": "rejected",
                    "reason": "peak_separation_rejected",
                    "measurement_valid": False,
                    "scale_valid": False,
                    "control_ready": False,
                    "requires_reselection": False,
                },
            }
            await sm.on_frame_tracked(Track2ControlPayload(t + 1.0, None, bad_state, {}))
            await sm.on_frame_tracked(Track2ControlPayload(t + 1.1, None, bad_state, {}))
            self.assertEqual(sm.current_state, SystemState.COORDINATE)
            await sm.on_frame_tracked(Track2ControlPayload(t + 1.2, None, bad_state, {}))
            self.assertEqual(sm.current_state, SystemState.FLIGHT)
            await bus.close()

        asyncio.run(scenario())

    def test_clock_sync_50ms_rtt_and_guard_epoch_recovery(self):
        from lighttrack_control.algorithms.clock_sync import ClockSync
        from lighttrack_control.config import TrackerGuardConfig
        from lighttrack_control.experimental.tracker_guard import GuardedTracker

        cs = ClockSync()
        for i in range(4):
            sent = 100.0 + i * 0.5
            tok = cs.request(sent)
            rtt = 0.038 if i == 3 else 0.004
            remote_ns = int((sent + rtt * 0.5 + 5.0) * 1e9)
            self.assertTrue(cs.observe(tok, remote_ns, sent + rtt))
        self.assertTrue(cs.locked(102.0))
        self.assertLess(cs.uncertainty, 0.005)

        gt = GuardedTracker(TrackerGuardConfig(enabled=True, recovery_s=0.2))
        gt.reset((640.0, 360.0), (80.0, 80.0), 10.0, 1280, 720)
        gt.on_clock_epoch_changed(10.5)
        self.assertIsNone(gt.guard.lost_reason)
        self.assertIsNone(gt.guard.recovery_started)

    def test_estimator_never_freezes_stream_during_recovery_or_reset(self):
        try:
            from lighttrack_control.application.estimation import EventDrivenEstimator
        except ImportError as exc:
            self.skipTest(f"Optional dependency missing locally: {exc}")

        class _DummyStreamer:
            def __init__(self):
                self.pushed = 0

            def push_to_pipeline(self, frame, **kwargs):
                self.pushed += 1

        class _DummyRenderer:
            def __init__(self, streamer):
                self.streamer = streamer

            def render(self, event, roll, system_state=None, *, estimator):
                self.streamer.push_to_pipeline(event.frame, timestamp=event.timestamp)

            def render_ekf(self, event, roll, system_state=None, *, estimator):
                self.streamer.push_to_pipeline(event.frame, timestamp=event.timestamp)

        est = EventDrivenEstimator.__new__(EventDrivenEstimator)
        est.is_tracking = True
        est.current_system_state = SystemState.FLIGHT
        est._tracking_started_at = 10.0
        est._estimation_started_at = 100.0  # Simulates ekf_force_reset ahead of frame.timestamp
        est._last_tracking_event = 10.0
        est._estimation_generation = 1
        est.last_vision_time = None
        est.streamer = _DummyStreamer()
        est.renderer = _DummyRenderer(est.streamer)
        est._vision_lock = asyncio.Lock()

        async def scenario():
            # Even when frame timestamp < _estimation_started_at (Recovery Scan + ekf_force_reset)
            # AND tracking_health.measurement_valid == False, video streaming MUST continue!
            for i in range(10):
                state = {
                    "target_pos": (640.0, 360.0),
                    "target_sz": (80.0, 80.0),
                    "cls_score": 0.3,
                    "tracking_health": {"status": "rejected", "reason": "recovery", "measurement_valid": False},
                }
                await est.on_vision_payload(Track2ControlPayload(99.5 + i * 0.03, b"frame", state, {}))
            # Also valid-looking state whose timestamp is older than _estimation_started_at
            await est.on_vision_payload(Track2ControlPayload(99.9, b"frame", {"target_pos": (640.0, 360.0), "target_sz": (80.0, 80.0), "cls_score": 0.99}, {}))

        asyncio.run(scenario())
        self.assertEqual(est.streamer.pushed, 11)


class SimulatorAndLogAnalyzerTests(unittest.TestCase):
    def test_bode_and_6dof_intercept_with_vehicle_profile(self):
        profile = json.loads(VEHICLE_PROFILE.read_text(encoding="utf-8"))
        ps = profile["plant_sysid"]
        ap = profile["ardupilot_recommended"]

        r_roll = sim_pid_pn.analyze_axis_bode(
            name="Roll", B=ps["B_roll_rad_s2"], tau_m=ps["tau_motor_roll_s"],
            td=ps["Td_roll_filtered_s"], kp=ap["ATC_RAT_RLL_P"], ki=ap["ATC_RAT_RLL_I"],
            kd=ap["ATC_RAT_RLL_D"], fltd_hz=ap["ATC_RAT_RLL_FLTD"], fltt_hz=ap["ATC_RAT_RLL_FLTT"],
        )
        r_pitch = sim_pid_pn.analyze_axis_bode(
            name="Pitch", B=ps["B_pitch_rad_s2"], tau_m=ps["tau_motor_pitch_s"],
            td=ps["Td_pitch_filtered_s"], kp=ap["ATC_RAT_PIT_P"], ki=ap["ATC_RAT_PIT_I"],
            kd=ap["ATC_RAT_PIT_D"], fltd_hz=ap["ATC_RAT_PIT_FLTD"], fltt_hz=ap["ATC_RAT_PIT_FLTT"],
        )
        r_yaw = sim_pid_pn.analyze_axis_bode(
            name="Yaw", B=ps["B_yaw_aero_rad_s2"], tau_m=ps["tau_motor_yaw_s"],
            td=ps["Td_yaw_filtered_s"], tau_z=ps["tau_z_yaw_s"],
            kp=ap["ATC_RAT_YAW_P"], ki=ap["ATC_RAT_YAW_I"], kd=ap["ATC_RAT_YAW_D"],
            flte_hz=ap["ATC_RAT_YAW_FLTE"], fltt_hz=ap["ATC_RAT_YAW_FLTT"],
        )
        self.assertGreaterEqual(r_roll["pm_deg"], 50.0)
        self.assertLessEqual(r_roll["peak_T_db"], 1.5)
        self.assertGreaterEqual(r_pitch["pm_deg"], 50.0)
        self.assertLessEqual(r_pitch["peak_T_db"], 1.5)
        self.assertGreaterEqual(r_yaw["pm_deg"], 60.0)

        tuned_pid = {
            "roll_p": ap["ATC_RAT_RLL_P"], "roll_i": ap["ATC_RAT_RLL_I"], "roll_d": ap["ATC_RAT_RLL_D"],
            "roll_fltd": ap["ATC_RAT_RLL_FLTD"],
            "pitch_p": ap["ATC_RAT_PIT_P"], "pitch_i": ap["ATC_RAT_PIT_I"], "pitch_d": ap["ATC_RAT_PIT_D"],
            "pitch_fltd": ap["ATC_RAT_PIT_FLTD"],
            "yaw_p": ap["ATC_RAT_YAW_P"], "yaw_i": ap["ATC_RAT_YAW_I"], "yaw_d": ap["ATC_RAT_YAW_D"],
            "yaw_flte": ap["ATC_RAT_YAW_FLTE"],
            "ang_rp_p": 4.5, "ang_yaw_p": 4.5,
        }
        for sc in ("stationary", "crossing", "maneuvering", "diving"):
            res = sim_pid_pn.run_intercept_sim(
                profile=profile,
                pn_params=profile["pn_guidance"],
                ctrl_params=dict(profile["controller"], atc_angle_max_deg=45.0),
                pid_params=tuned_pid,
                scenario=sc,
                battery_mode="mid",
            )
            self.assertTrue(res["hit"], f"Missed {sc}: {res}")
            self.assertLessEqual(res["max_tilt_deg"], 45.5)

    def test_analyze_thrust_sysid_recovers_synthetic_plant_and_battery_sag(self):
        # Ground-truth vertical plant: K = 29.0 m/s^2/u, tau = 0.056 s, Td = 0.020 s, R_int = 45 mOhm
        fs = 200.0
        dt = 1.0 / fs
        dur = 40.0
        n = int(dur * fs)
        K_true, tau_true, td_true = 29.0, 0.056, 0.020
        delay_steps = round(td_true * fs)
        hover = 0.3377

        u_series = []
        y_series = []
        y_state = 0.0
        delay_buf = [0.0] * (delay_steps + 1)
        idx = 0
        # Logarithmic chirp 0.2 -> 10 Hz
        f0, f1 = 0.2, 10.0
        k_chirp = math.log(f1 / f0) / dur
        for i in range(n):
            t = i * dt
            phase = 2.0 * math.pi * f0 * (math.exp(k_chirp * t) - 1.0) / k_chirp
            du = 0.08 * math.sin(phase)
            u_val = hover + du
            du_del = delay_buf[idx]
            delay_buf[idx] = du
            idx = (idx + 1) % len(delay_buf)
            y_state += ((K_true * du_del - y_state) / tau_true) * dt
            u_series.append(u_val)
            y_series.append(y_state)

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            with (d / "PARM.csv").open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["TimeUS", "Name", "Value"])
                w.writerow([0, "MOT_THST_HOVER", hover])
                w.writerow([0, "MOT_THST_EXPO", 0.68])
            with (d / "RATE.csv").open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["TimeUS", "AOut"])
                for i, u in enumerate(u_series):
                    w.writerow([int(i * dt * 1e6), f"{u:.6f}"])
            with (d / "IMU.csv").open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["TimeUS", "I", "AccZ"])
                for i, y in enumerate(y_series):
                    # ArduPilot body AccZ = -(g + a_z_up)
                    w.writerow([int(i * dt * 1e6), 0, f"{-(9.80665 + y):.6f}"])
            with (d / "BAT.csv").open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["TimeUS", "Volt", "Curr"])
                for i in range(0, n, 20):
                    curr = 10.0 + 30.0 * (u_series[i] - hover + 0.1)
                    volt = 23.0 - 0.045 * curr
                    w.writerow([int(i * dt * 1e6), f"{volt:.4f}", f"{curr:.4f}"])

            report = analyze_thrust_sysid.analyze_thrust_log(d, fs_hz=100.0, coh_threshold=0.70)
            fit = report["fit"]
            self.assertGreater(fit["mean_coherence"], 0.95)
            self.assertAlmostEqual(fit["K_thr_da_z_du"], K_true, delta=1.5)
            self.assertAlmostEqual(fit["tau_thr_s"], tau_true, delta=0.008)
            self.assertAlmostEqual(fit["Td_thr_s"], td_true, delta=0.008)
            self.assertAlmostEqual(report["battery_sag"]["R_int_mohm"], 45.0, delta=1.0)

    def test_analyze_drag_runs_cancels_wind_and_recovers_cda_and_ek3_params(self):
        # Ground truth: mass=2.27 kg, rho=1.225, CdA_fwd=0.075 m^2, CdA_lat=0.085 m^2, m_coef=0.08 1/s
        mass = 2.27
        rho = 1.225
        g = 9.80665
        cda_fwd = 0.075
        cda_lat = 0.085
        m_coef = 0.08
        c2_fwd = 0.5 * rho * cda_fwd / mass
        c2_lat = 0.5 * rho * cda_lat / mass
        wind_n = 3.0  # 3 m/s North wind (ground speed = air speed + wind)

        def steady_v(deg, c2):
            rhs = g * math.tan(math.radians(deg))
            return (-m_coef + math.sqrt(m_coef * m_coef + 4.0 * c2 * rhs)) / (2.0 * c2)

        # Build synthetic timeline: paired forward runs at 20, 30, 45 deg + paired lateral runs at 25 deg
        att_rows = []
        xkf_rows = []
        t = 0.0
        dt = 0.05

        def emit_segment(dur_s, roll_d, pitch_d, yaw_d, vn_val, ve_val):
            nonlocal t
            steps = int(dur_s / dt)
            for _ in range(steps):
                tus = int(t * 1e6)
                att_rows.append((tus, roll_d, pitch_d, yaw_d))
                xkf_rows.append((tus, 0, vn_val, ve_val))
                t += dt

        # Forward runs: North (yaw=0) and South (yaw=180)
        for deg in (20.0, 30.0, 45.0):
            va = steady_v(deg, c2_fwd)
            emit_segment(5.0, 0.0, -deg, 0.0, va + wind_n, 0.0)
            emit_segment(2.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            emit_segment(5.0, 0.0, -deg, 180.0, -(va - wind_n), 0.0)
            emit_segment(2.0, 0.0, 0.0, 180.0, 0.0, 0.0)

        # Lateral runs at 25 deg: yaw=90 (right=South, left=North)
        va_lat = steady_v(25.0, c2_lat)
        emit_segment(5.0, +25.0, 0.0, 90.0, -(va_lat - wind_n), 0.0)
        emit_segment(2.0, 0.0, 0.0, 90.0, 0.0, 0.0)
        emit_segment(5.0, -25.0, 0.0, 90.0, va_lat + wind_n, 0.0)

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            with (d / "ATT.csv").open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["TimeUS", "Roll", "Pitch", "Yaw"])
                w.writerows(att_rows)
            with (d / "XKF1.csv").open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["TimeUS", "C", "VN", "VE"])
                w.writerows(xkf_rows)

            report = analyze_drag_runs.analyze_drag_log(d, mass_kg=mass, rho=rho)
            self.assertIsNotNone(report["forward"])
            self.assertEqual(report["forward"]["paired_count"], 3)
            self.assertAlmostEqual(report["forward"]["CdA_m2"], cda_fwd, delta=0.004)
            self.assertAlmostEqual(report["forward"]["EK3_DRAG_BCOEF"], mass / cda_fwd, delta=1.5)
            self.assertAlmostEqual(report["forward"]["EK3_DRAG_MCOEF_est"], m_coef, delta=0.01)
            self.assertIsNotNone(report["lateral"])
            self.assertEqual(report["lateral"]["paired_count"], 1)


if __name__ == "__main__":
    unittest.main()

"""Tests for MjpegPreviewServer, EventBus, StatesHandler, and BoxGuard."""

import asyncio
import http.client
import json
import math
import time
import unittest

from lighttrack_control.algorithms.guidance_law import ProportionalNavigationLaw
from lighttrack_control.application.controller import DroneController
from lighttrack_control.application.guidance import CoordinatedNavigationHandler
from lighttrack_control.application.state_manager import StatesHandler
from lighttrack_control.config import TrackerGuardConfig
from lighttrack_control.domain.events import Event, Track2ControlPayload
from lighttrack_control.domain.states import SystemState
from lighttrack_control.experimental.tracker_guard import BoxGuard
from lighttrack_control.infrastructure.event_bus import EventBus
from lighttrack_control.infrastructure.mjpeg_preview import MjpegPreviewServer


class MjpegPreviewServerTests(unittest.TestCase):
    def test_status_fps_decay_and_zero_span_safety(self):
        fake_jpeg = b"\xff\xd8\xff\xe0TESTJPEG\xff\xd9"
        server = MjpegPreviewServer(host="127.0.0.1", port=0, stale_fps_s=0.12)
        try:
            self.assertEqual(server.status_snapshot()["fps"], 0.0)
            server.publish_jpeg(fake_jpeg, capture_ns=100, state="FLIGHT", tracking=True)
            time.sleep(0.02)
            server.publish_jpeg(fake_jpeg, capture_ns=200, state="COORDINATE", tracking=True)
            status = server.status_snapshot()
            self.assertEqual(status["frames"], 2)
            self.assertEqual(status["state"], "COORDINATE")
            self.assertTrue(status["tracking"])
            self.assertGreater(status["fps"], 0.0)

            # Force identical timestamps to ensure ZeroDivisionError cannot happen
            server._frame_times.clear()
            now_ns = time.monotonic_ns()
            server._frame_times.extend([now_ns, now_ns])
            self.assertEqual(server.status_snapshot()["fps"], 0.0)

            # Stale FPS decays to 0.0 instead of sticking forever
            time.sleep(0.15)
            self.assertEqual(server.status_snapshot()["fps"], 0.0)
        finally:
            server.close()

    def test_http_endpoints_and_multipart_stream(self):
        fake_jpeg = b"\xff\xd8\xff\xe0TESTJPEG\xff\xd9"
        with MjpegPreviewServer(host="127.0.0.1", port=0, stale_fps_s=0.5).start() as server:
            port = server.bound_port
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2.0)
            try:
                try:
                    conn.request("GET", "/")
                except PermissionError:
                    self.skipTest("Loopback socket connect blocked by sandbox")
                resp = conn.getresponse()
                body = resp.read()
                self.assertEqual(resp.status, 200)
                self.assertIn(b"LightTrack", body)

                conn.request("GET", "/clock")
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                self.assertGreater(int(resp.read().decode()), 0)

                server.publish_jpeg(fake_jpeg, capture_ns=100, state="FLIGHT", tracking=True)
                time.sleep(0.02)
                server.publish_jpeg(fake_jpeg, capture_ns=200, state="COORDINATE", tracking=True)

                conn.request("GET", "/status")
                resp = conn.getresponse()
                status = json.loads(resp.read().decode())
                self.assertEqual(status["frames"], 2)
                self.assertEqual(status["state"], "COORDINATE")
                self.assertTrue(status["tracking"])
                self.assertGreater(status["fps"], 0.0)

                conn.request("GET", "/camera.mjpg")
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                self.assertIn("multipart/x-mixed-replace", resp.getheader("Content-Type"))
                chunk = resp.read1(512)
                self.assertIn(b"--lighttrack-frame", chunk)
                self.assertIn(b"X-Frame: 2", chunk)
                self.assertIn(fake_jpeg, chunk)
            finally:
                conn.close()


class EventBusAndStateMachineTests(unittest.TestCase):
    def test_state_transitions_and_anomaly_recovery(self):
        async def scenario():
            bus = EventBus()
            states = StatesHandler(bus, stable_frame_threshold=2)
            seen_states = []

            async def record_state(event):
                seen_states.append(event.data)

            bus.subscribe("state_changed", record_state)
            t = time.monotonic()
            await states.on_frame_received(Event(t, None))
            await states.on_tracker_initialized(Event(t, True))
            await states.on_nn_initialized(Event(t, True))
            await states.on_mavlink_initialized(Event(t, True))
            await states.on_controller_initialized(Event(t, True))
            await asyncio.sleep(0.01)
            self.assertEqual(states.current_state, SystemState.FLIGHT)

            await states.on_tracking_start(Event(t + 0.05, (100, 100, 50, 50)))
            good_state = {"cls_score": 0.9, "target_pos": (640.0, 360.0), "target_sz": (60.0, 60.0)}
            await states.on_frame_tracked(Track2ControlPayload(t + 0.10, None, good_state))
            await states.on_frame_tracked(Track2ControlPayload(t + 0.15, None, good_state))
            await asyncio.sleep(0.01)
            self.assertEqual(states.current_state, SystemState.COORDINATE)

            await states.on_tracking_anomaly(Event(t + 0.20, "High NIS"))
            await asyncio.sleep(0.01)
            self.assertEqual(states.current_state, SystemState.FLIGHT)
            await bus.close()
            self.assertEqual(seen_states, [SystemState.FLIGHT, SystemState.COORDINATE, SystemState.FLIGHT])

        asyncio.run(scenario())


class BoxGuardTests(unittest.TestCase):
    def test_box_guard_rejects_sustained_size_ramp(self):
        guard = BoxGuard(TrackerGuardConfig(enabled=True))
        guard.reset((640.0, 360.0), (100.0, 100.0), 0.0, 1280, 720)
        rejected = False
        for i in range(1, 15):
            t = i / 30.0
            size = 100.0 * (1.12 ** i)
            guard.begin_frame(t)
            reason, _full, _rebase = guard.assess((640.0, 360.0), (size, size), 0.85)
            if reason == "neural:size_rate":
                rejected = True
                break
        self.assertTrue(rejected)


class GuidanceAndControllerTests(unittest.TestCase):
    def test_pure_proportional_navigation_law(self):
        law = ProportionalNavigationLaw(n_lat=1.5, n_vert=2.5)
        r1 = law.compute(
            now=10.0,
            lambda_dot_yaw=0.2,
            lambda_dot_pitch=-0.1,
            vc_estimate=10.0,
            smoothed_scale=50.0,
            scale_rate=10.0,
            scale_valid=True,
        )
        self.assertAlmostEqual(r1["a_lat"], 3.0)
        self.assertAlmostEqual(r1["a_z"], -2.5)
        self.assertAlmostEqual(r1["t_go"], 5.0)

        # Invalid scale resets t_go to 30.0 (no sprint)
        r2 = law.compute(
            now=10.05,
            lambda_dot_yaw=0.0,
            lambda_dot_pitch=0.0,
            vc_estimate=4.0,
            smoothed_scale=50.0,
            scale_rate=40.0,
            scale_valid=False,
        )
        self.assertAlmostEqual(r2["t_go"], 30.0)

    def test_guidance_handler_and_controller_roll_compensated_yaw(self):
        class _FakeSync:
            epoch = 1

        class _FakeMavlink:
            synchronizer = _FakeSync()

            def __init__(self):
                self.sent = []

            def guid_options_confirmed(self, expected):
                return expected == 8

            def send_attitude_target_n(self, q, mask, r, p, y, thrust):
                self.sent.append((q, mask, thrust))

        async def scenario():
            bus = EventBus()
            mav = _FakeMavlink()
            guidance = CoordinatedNavigationHandler(bus)
            ctrl = DroneController(mav, bus, static_debug=False)
            ctrl.BASE_HOVER_THRUST = 0.10  # Tests min_thrust floor >= 0.05
            ctrl.controller_ready = True

            bus.subscribe("state_changed", guidance.on_state_changed)
            bus.subscribe("state_changed", ctrl.on_state_changed)
            bus.subscribe("estimation_data", guidance.compute_acceleration)
            bus.subscribe("guidance_data", ctrl.run_controller)

            t0 = time.monotonic() - 0.1
            await bus.publish("state_changed", Event(t0, SystemState.COORDINATE))
            await asyncio.sleep(0.01)

            # Target vertically below center while rolled 90 deg right -> horizontal yaw shift
            t1 = time.monotonic()
            await bus.publish(
                "estimation_data",
                Event(
                    t1,
                    {
                        "vis_timestamp": t1,
                        "lambda_dot_yaw": 0.0,
                        "lambda_dot_pitch": 0.0,
                        "Vc_estimate": 4.0,
                        "smoothed_scale": 60.0,
                        "scale_rate": 0.0,
                        "scale_valid": True,
                        "vis_cx": 640.0,
                        "vis_cy": 460.0,
                        "drone_yaw": 0.0,
                        "drone_roll": math.pi / 2.0,
                        "cam_fx": 1000.0,
                        "cam_fy": 1000.0,
                        "cam_cx": 640.0,
                        "cam_cy": 360.0,
                        "timing": {"clock_epoch": 1},
                    },
                ),
            )
            await asyncio.sleep(0.02)
            await bus.close()

            self.assertEqual(len(mav.sent), 1)
            _q, _mask, thrust = mav.sent[0]
            self.assertGreaterEqual(thrust, 0.05)
            # With roll=+pi/2 and cy>cam_cy, roll-leveled yaw must be negative (rate-limited)
            self.assertIsNotNone(ctrl._commanded_yaw_rad)
            self.assertLess(ctrl._commanded_yaw_rad, 0.0)

        asyncio.run(scenario())


if __name__ == "__main__":
    unittest.main()

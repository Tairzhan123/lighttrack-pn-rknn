import asyncio
import time
import math
import logging
from lighttrack_control.domain.events import Event, TrackingStopPayload
from lighttrack_control.domain.geometry import roll_leveled_angles
from lighttrack_control.domain.states import SystemState
from lighttrack_control.domain.validation import VISION_TIMEOUT, finite_number

logger = logging.getLogger(__name__)


def _wrap_angle(angle):
    return math.atan2(math.sin(angle), math.cos(angle))

def euler_to_quaternion(roll, pitch, yaw):
    cr = math.cos(roll * 0.5)
    sr = math.sin(roll * 0.5)
    cp = math.cos(pitch * 0.5)
    sp = math.sin(pitch * 0.5)
    cy = math.cos(yaw * 0.5)
    sy = math.sin(yaw * 0.5)
    return [
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy
    ]

class DroneController:
    def __init__(self, mavlink_reader, bus, *, static_debug=False, controller_config=None):
        self.static_debug = static_debug
        logger.info("Controller static_debug=%s", static_debug)
        self.current_roll_rad = 0.0
        self.current_pitch_rad = 0.0
        self.current_yaw_rad = 0.0

        self.MAX_ROLL_RATE = 3.5 if controller_config is None else float(controller_config.max_roll_rate)
        self.MAX_PITCH_RATE = 3.0 if controller_config is None else float(controller_config.max_pitch_rate)
        self.MAX_YAW_RATE = 2.0 if controller_config is None else float(controller_config.max_yaw_rate)
        tilt_deg = 45.0 if controller_config is None else float(controller_config.tilt_limit_deg)
        self.TILT_LIMIT = math.radians(tilt_deg)

        self.cam_fx = 1280 / (2.0 * math.tan(math.radians(65.56) / 2.0))
        self.cam_fy = self.cam_fx
        self.cam_cx = 640
        self.cam_cy = 360
        self._commanded_yaw_rad = None

        self.BASE_HOVER_THRUST = 0.305 if controller_config is None else float(controller_config.hover_throttle)
        self.THST_EXPO = 0.68 if controller_config is None else float(controller_config.thst_expo)
        self.MAX_THRUST = 0.88 if controller_config is None else float(controller_config.max_thrust)
        self.ROLL_SMOOTH_TAU_S = 0.036 if controller_config is None else float(controller_config.roll_smooth_tau_s)
        self.PITCH_SMOOTH_TAU_S = 0.093 if controller_config is None else float(controller_config.pitch_smooth_tau_s)
        self.YAW_SMOOTH_TAU_S = 0.048 if controller_config is None else float(controller_config.yaw_smooth_tau_s)
        self.thrust_gain_da_z_du = (
            25.145 if controller_config is None
            else (None if controller_config.thrust_gain_da_z_du is None else float(controller_config.thrust_gain_da_z_du))
        )
        self.CAMERA_PITCH_RAD = math.radians(0.0 if controller_config is None else float(controller_config.camera_pitch_deg))
        self.FOV_PITCH_GUARD_ENABLED = True if controller_config is None else bool(controller_config.fov_pitch_guard_enabled)
        self.FOV_TOP_MARGIN_PX = 48.0 if controller_config is None else float(controller_config.fov_top_margin_px)

        self.test_hover_latched = False
        self.locked_yaw_rad = 0.0

        self.log_counter = 0

        self.mavlink_data_handler = mavlink_reader

        self.is_engaging = False

        self.CONTROL_LOOP_DT = 0.05

        self.bus = bus
        self.flight_log = None

        self.last_loop_time = None

        self.type_mask = 1 | 2 | 4 #0b00000111

        self.frames_count = 0
        self.loopTime = 30

        self.current_system_state = None

        self.controller_ready = False

        self.min_thrust_coeff = 0.15 if controller_config is None else float(controller_config.min_thrust_coeff)
        self._tracking_generation = 0
        self._last_tracking_event = float("-inf")
        self._tracking_requested = False
        self._start_task = None
        self._mode_lock = asyncio.Lock()
        self._last_guidance_time = None
        self._last_guidance_timestamp = float("-inf")
        self._last_state_event = float("-inf")
        self._options_wait_since = None
        self.OPTIONS_CONFIRMATION_TIMEOUT = 3.0
        self._shutting_down = False
        self._mode_owned = False
        self._guided_mode_seen = False
        self._last_mode_event = float("-inf")
        self._level_yaw_rad = None

    def _accept_tracking_event(self, event, starting):
        if starting and self._shutting_down:
            return False
        if not finite_number(event.timestamp) or event.timestamp < self._last_tracking_event:
            return False
        if starting and event.timestamp == self._last_tracking_event and not self._tracking_requested:
            return False  # Stop wins when timestamps are identical.
        self._last_tracking_event = event.timestamp
        self._tracking_generation += 1
        self._tracking_requested = starting
        self.controller_ready = False
        return True

    async def on_tracking_start(self, event: Event):
        if not self._accept_tracking_event(event, starting=True):
            return
        self.current_roll_rad = self.current_pitch_rad = 0.0
        self._commanded_yaw_rad = None
        self._level_yaw_rad = None
        self.is_engaging = False
        self._options_wait_since = None
        self._last_guidance_time = None
        self._last_guidance_timestamp = float("-inf")
        self.frames_count = self.log_counter = 0
        self.loopTime = time.monotonic()
        generation = self._tracking_generation
        self._guided_mode_seen = False
        previous_start = self._start_task
        self._start_task = asyncio.current_task()
        if previous_start is not None and previous_start is not self._start_task:
            previous_start.cancel()
        try:
            hover_thr = await self.mavlink_data_handler.get_hover_throttle_norm_async()
            if not finite_number(hover_thr) or not 0 < hover_thr <= 1:
                raise ValueError("Invalid hover throttle received")
            if generation != self._tracking_generation:
                return
            await self.bus.publish("got_hover_throttle", Event(time.monotonic(), True))
            async with self._mode_lock:
                if generation != self._tracking_generation:
                    return
                self._mode_owned = True  # A request may reach the FC before cancellation.
                await self.mavlink_data_handler.set_mode_id(20)
                if generation != self._tracking_generation:
                    return
                self._guided_mode_seen = True
            self.BASE_HOVER_THRUST = hover_thr
            sync = self.mavlink_data_handler.synchronizer
            latest = sync.get_at_time(time.monotonic())
            if latest is None:
                raise RuntimeError("No fresh attitude available at tracking start")
            if not all(finite_number(value) for value in latest[:3]):
                raise RuntimeError("Invalid attitude at tracking start")
            # Begin smoothing from this run's measured attitude, never an old command.
            self.current_roll_rad, self.current_pitch_rad = latest[:2]
            self.current_yaw_rad = latest[2]
            self.locked_yaw_rad = latest[2]
            self.is_engaging = True
            self.last_loop_time = time.monotonic()
            self._last_guidance_time = self.last_loop_time
            self._last_guidance_timestamp = float("-inf")
            self.test_hover_latched = False
            self.controller_ready = True
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if generation == self._tracking_generation:
                print(f"Tracking start failed; control remains disabled: {exc}")
                await self.bus.publish("tracking_stop", Event(time.monotonic(), None))
        finally:
            if self._start_task is asyncio.current_task():
                self._start_task = None

    async def on_tracking_stop(self, event: Event):
        if not self._accept_tracking_event(event, starting=False):
            return
        if self._start_task is not None and self._start_task is not asyncio.current_task():
            self._start_task.cancel()
        self.is_engaging = False
        self.current_roll_rad = self.current_pitch_rad = 0.0
        self._commanded_yaw_rad = None
        self._level_yaw_rad = None
        self.last_loop_time = None
        self._last_guidance_timestamp = float("-inf")
        self._last_guidance_time = None
        self._options_wait_since = None
        self.test_hover_latched = False
        self.locked_yaw_rad = 0.0
        self.current_yaw_rad = 0.0
        self._guided_mode_seen = False
        preserve_mode = (isinstance(event.data, TrackingStopPayload)
                         and event.data.preserve_flight_mode)
        try:
            async with self._mode_lock:
                # A newer operator start supersedes this queued stop request.
                if not self._tracking_requested:
                    if not preserve_mode:
                        await self.mavlink_data_handler.set_mode('ALT_HOLD')
                    self._mode_owned = False
        finally:
            await self.bus.publish("phase_latched", Event(time.monotonic(), False))

    async def on_current_mode_id_received(self, event: Event):
        if (not finite_number(event.timestamp)
                or event.timestamp < self._last_mode_event):
            return
        self._last_mode_event = event.timestamp
        if not self._tracking_requested or event.timestamp < self._last_tracking_event:
            return
        if event.data == 20:
            self._guided_mode_seen = True
            return
        # During entry, old-mode heartbeats can precede the mode confirmation.
        if not self._guided_mode_seen:
            return
        stop = Event(time.monotonic(), TrackingStopPayload(preserve_flight_mode=True))
        # Invalidate commands before yielding to the other tracking subscribers.
        self._accept_tracking_event(stop, starting=False)
        self.is_engaging = False
        self._mode_owned = False
        if self._start_task is not None:
            self._start_task.cancel()
        logger.info("Flight mode changed to %s; stopping tracking", event.data)
        await self.bus.publish("tracking_stop", stop)

    async def shutdown(self):
        """Stop while the telemetry reader is still available for acknowledgments."""
        active = self._mode_owned or self._tracking_requested or self.controller_ready
        self._shutting_down = True
        self.controller_ready = False
        if active:
            try:
                await self.on_tracking_stop(Event(time.monotonic(), None))
            finally:
                await self.mavlink_data_handler.restore_guid_options()

    async def check_guidance_timeout(self):
        if (not self.controller_ready
                or self.current_system_state not in (SystemState.FLIGHT, SystemState.COORDINATE)):
            return
        now = time.monotonic()
        expected = 8 if (self.current_system_state == SystemState.COORDINATE or self.static_debug) else 0
        if self.mavlink_data_handler.guid_options_confirmed(expected):
            self._options_wait_since = None
        stale = (self.current_system_state == SystemState.COORDINATE
                 and self._last_guidance_time is not None
                 and now - self._last_guidance_time > VISION_TIMEOUT)
        unconfirmed = (self._options_wait_since is not None
                       and now - self._options_wait_since > self.OPTIONS_CONFIRMATION_TIMEOUT)
        if stale or unconfirmed:
            self.controller_ready = False
            self.is_engaging = False
            await self.bus.publish("tracking_stop", Event(time.monotonic(), None))

    async def run_watchdog(self):
        while True:
            await asyncio.sleep(self.CONTROL_LOOP_DT)
            await self.maintain_level_flight()
            await self.check_guidance_timeout()

    async def maintain_level_flight(self):
        """Keep requesting level attitude during acquisition, even without vision."""
        if (not self.controller_ready or self._shutting_down
                or not self._tracking_requested or not self._mode_owned
                or not self._guided_mode_seen
                or self.current_system_state != SystemState.FLIGHT
                or self.mavlink_data_handler.current_mode_id != 20):
            return
        now = time.monotonic()
        latest = self.mavlink_data_handler.synchronizer.get_at_time(now)
        if latest is None or not all(finite_number(value) for value in latest[:3]):
            return
        expected = 8 if self.static_debug else 0
        if not self.mavlink_data_handler.guid_options_confirmed(expected):
            if self._options_wait_since is None:
                self._options_wait_since = now
            return
        self._options_wait_since = None
        if self._level_yaw_rad is None:
            self._level_yaw_rad = latest[2]
        q = euler_to_quaternion(0.0, 0.0, self._level_yaw_rad)
        # GUID_OPTIONS=0: 0.5 requests zero climb. Static debug keeps raw thrust
        # semantics (8) and its existing fixed hover-thrust restriction.
        thrust = self.BASE_HOVER_THRUST if self.static_debug else 0.5
        self.mavlink_data_handler.send_attitude_target_n(q, self.type_mask, 0.0, 0.0, 0.0, thrust)
        actual_dt = None if self.last_loop_time is None else max(0.001, now-self.last_loop_time)
        self.current_roll_rad = self.current_pitch_rad = 0.0
        self.current_yaw_rad = self._level_yaw_rad
        self.last_loop_time = now
        if self.flight_log is not None and self.flight_log.enabled:
            self.flight_log.record("control", control_mode="level_flight",
                a_lat=0.0, a_lon=0.0, a_z=0.0, effective_g=9.81,
                unsmoothed_roll_rad=0.0, unsmoothed_pitch_rad=0.0,
                commanded_roll_rad=0.0, commanded_pitch_rad=0.0,
                commanded_yaw_rad=self._level_yaw_rad, quaternion=q,
                sent_thrust=thrust, hover_thrust=self.BASE_HOVER_THRUST,
                thrust_mode="raw_thrust" if self.static_debug else "climb_rate",
                dt=actual_dt, cycle_start_monotonic=now, guid_options=expected,
                type_mask=self.type_mask, command_sent=True, decision="sent")

    async def on_state_changed(self, event: Event):
        """Listens for global state changes broadcasted by StatesHandler"""
        if event.timestamp < max(self._last_state_event, self._last_tracking_event):
            return
        self._last_state_event = event.timestamp
        if event.data != self.current_system_state:
            self._level_yaw_rad = None
            self._commanded_yaw_rad = None
            self._last_guidance_timestamp = float("-inf")
            self.frames_count = self.log_counter = 0
            self.loopTime = time.monotonic()
            if event.data == SystemState.FLIGHT:
                # Clear the failed attempt immediately, even while waiting for
                # GUID_OPTIONS or fresh telemetry before the first level send.
                self.current_roll_rad = self.current_pitch_rad = 0.0
                self.current_yaw_rad = self.locked_yaw_rad = 0.0
                self.test_hover_latched = False
            # Recovery sends neutral commands independently of guidance.
            self.last_loop_time = time.monotonic()
            self._last_guidance_time = self.last_loop_time
        self.current_system_state = event.data
        self._options_wait_since = (time.monotonic() if self.controller_ready
                                   and event.data in (SystemState.FLIGHT, SystemState.COORDINATE) else None)
        print(f"[Control] Operational mode updated to: {self.current_system_state.name}")

    async def run_controller(self, event: Event):
        if (not self.controller_ready or self._shutting_down
                or self.current_system_state != SystemState.COORDINATE):
            return
        cycle_start = time.monotonic()
        data = event.data
        if not isinstance(data, dict):
            return
        timing = data.get('timing', {})
        if ('clock_epoch' in timing
                and timing['clock_epoch'] != self.mavlink_data_handler.synchronizer.epoch):
            return
        vis_timestamp = data.get("vis_timestamp")
        if (not finite_number(vis_timestamp)
                or not 0 <= cycle_start - vis_timestamp <= VISION_TIMEOUT
                or vis_timestamp < self._last_tracking_event
                or vis_timestamp < self._last_state_event
                or vis_timestamp <= self._last_guidance_timestamp):
            await self.check_guidance_timeout()
            return
        required = ("drone_yaw", "a_lat", "smoothed_a_lon", "a_z", "cx", "cy", "t_go")
        if not all(finite_number(data.get(key)) for key in required):
            return
        self.current_yaw_rad = data.get("drone_yaw")
        time_to_reach = data.get("t_go")
        a_lat = data.get("a_lat")
        a_lon = data.get("smoothed_a_lon")
        a_z = data.get("a_z")
        cx = data.get("cx")
        cy = data.get("cy")
        cam_fx = self.cam_fx if data.get("cam_fx") is None else data["cam_fx"]   # fallback to self default
        cam_cx = self.cam_cx if data.get("cam_cx") is None else data["cam_cx"]

        if not finite_number(cam_fx) or cam_fx <= 0 or not finite_number(cam_cx):
            return
        self._last_guidance_timestamp = vis_timestamp
        self._last_guidance_time = vis_timestamp
        expected_options = 8
        if not self.mavlink_data_handler.guid_options_confirmed(expected_options):
            if self.flight_log is not None and self.flight_log.enabled:
                self.flight_log.record("control", vis_timestamp=vis_timestamp,
                    command_sent=False, decision="waiting_for_guid_options", expected_options=8)
            if self._options_wait_since is None:
                self._options_wait_since = cycle_start
            await self.check_guidance_timeout()
            return
        self._options_wait_since = None

        if self.current_system_state == SystemState.COORDINATE:
            cam_fy = self.cam_fy if data.get("cam_fy") is None else data["cam_fy"]
            cam_cy = self.cam_cy if data.get("cam_cy") is None else data["cam_cy"]
            drone_roll = data.get("drone_roll", 0.0)
            if not finite_number(cam_fy) or cam_fy <= 0:
                cam_fy = cam_fx
            if not finite_number(cam_cy):
                cam_cy = self.cam_cy
            if not finite_number(drone_roll):
                drone_roll = 0.0

            desired_yaw_rel, _ = roll_leveled_angles(
                cx, cy, cam_fx, cam_fy, cam_cx, cam_cy, drone_roll
            )
            raw_yaw_target = self.current_yaw_rad + desired_yaw_rel

            effective_g = max(3.0, 9.81 + a_z)

            target_roll_rad = math.atan2(a_lat, effective_g)
            target_pitch_rad = math.atan2(-a_lon, effective_g)

            # Dynamic FOV pitch guard for fixed cameras: never pitch nose-down so
            # steep that the target exits the top edge of the image sensor.
            pitch_fov_min_rad = None
            if self.FOV_PITCH_GUARD_ENABLED:
                drone_pitch = data.get("drone_pitch")
                measured_pitch_rel = data.get("measured_pitch_rel")
                if not finite_number(measured_pitch_rel) and finite_number(cy):
                    _, measured_pitch_rel = roll_leveled_angles(
                        cx, cy, cam_fx, cam_fy, cam_cx, cam_cy, drone_roll
                    )
                if finite_number(drone_pitch) and finite_number(measured_pitch_rel):
                    target_h = data.get("target_height")
                    box_half_ang = (
                        math.atan2(0.5 * min(float(target_h), 0.5 * cam_cy), cam_fy)
                        if finite_number(target_h) and float(target_h) > 0.0
                        else 0.0
                    )
                    max_cam_elev = max(
                        math.radians(5.0),
                        math.atan2(max(10.0, cam_cy - self.FOV_TOP_MARGIN_PX), cam_fy) - box_half_ang,
                    )
                    lambda_pitch_abs = float(drone_pitch) + self.CAMERA_PITCH_RAD + float(measured_pitch_rel)
                    pitch_fov_min_rad = min(
                        math.radians(5.0),
                        lambda_pitch_abs - self.CAMERA_PITCH_RAD - max_cam_elev,
                    )
                    if target_pitch_rad < pitch_fov_min_rad:
                        target_pitch_rad = pitch_fov_min_rad

            # Combined vector tilt clamping so total tilt never exceeds ATC_ANGLE_MAX
            tilt_norm = math.hypot(target_roll_rad, target_pitch_rad)
            if tilt_norm > self.TILT_LIMIT and tilt_norm > 1e-9:
                scale = self.TILT_LIMIT / tilt_norm
                target_roll_rad *= scale
                target_pitch_rad *= scale
            unsmoothed_roll_rad = target_roll_rad
            unsmoothed_pitch_rad = target_pitch_rad

            min_thrust = max(0.05, self.BASE_HOVER_THRUST - self.min_thrust_coeff)

            actual_dt = max(0.001, cycle_start - self.last_loop_time)
            # dt-invariant exponential smoothing (consistent across 20/30/60 Hz vision loops)
            alpha_roll = 1.0 - math.exp(-actual_dt / max(1e-4, self.ROLL_SMOOTH_TAU_S))
            alpha_pitch = 1.0 - math.exp(-actual_dt / max(1e-4, self.PITCH_SMOOTH_TAU_S))
            alpha_yaw = 1.0 - math.exp(-actual_dt / max(1e-4, self.YAW_SMOOTH_TAU_S))

            target_roll_rad = self.current_roll_rad + alpha_roll * (target_roll_rad - self.current_roll_rad)
            target_pitch_rad = self.current_pitch_rad + alpha_pitch * (target_pitch_rad - self.current_pitch_rad)

            max_delta_roll = self.MAX_ROLL_RATE * actual_dt
            max_delta_pitch = self.MAX_PITCH_RATE * actual_dt
            max_delta_yaw = self.MAX_YAW_RATE * actual_dt

            if abs(target_roll_rad - self.current_roll_rad) > max_delta_roll:
                target_roll_rad = self.current_roll_rad + math.copysign(max_delta_roll, target_roll_rad - self.current_roll_rad)
            if abs(target_pitch_rad - self.current_pitch_rad) > max_delta_pitch:
                target_pitch_rad = self.current_pitch_rad + math.copysign(max_delta_pitch, target_pitch_rad - self.current_pitch_rad)

            prev_yaw = self.current_yaw_rad if self._commanded_yaw_rad is None else self._commanded_yaw_rad
            yaw_err = _wrap_angle(raw_yaw_target - prev_yaw)
            smoothed_yaw_step = yaw_err * alpha_yaw
            if abs(smoothed_yaw_step) > max_delta_yaw:
                smoothed_yaw_step = math.copysign(max_delta_yaw, smoothed_yaw_step)
            target_yaw_abs = _wrap_angle(prev_yaw + smoothed_yaw_step)
            self._commanded_yaw_rad = target_yaw_abs

            self.current_roll_rad = target_roll_rad
            self.current_pitch_rad = target_pitch_rad

            if self.thrust_gain_da_z_du is not None and self.thrust_gain_da_z_du > 0.0:
                vertical_thrust = self.BASE_HOVER_THRUST + (effective_g - 9.81) / self.thrust_gain_da_z_du
            else:
                vertical_thrust = (effective_g / 9.81) * self.BASE_HOVER_THRUST
            cos_tilt = max(0.15, math.cos(target_roll_rad) * math.cos(target_pitch_rad))
            total_thrust = vertical_thrust / cos_tilt
            target_thrust = max(min_thrust, min(self.MAX_THRUST, total_thrust))
            command_thrust = self.BASE_HOVER_THRUST if self.static_debug else target_thrust
            self.log_counter += 1
            if self.log_counter % 5 == 0:
                pitch_deg = math.degrees(self.current_pitch_rad)
                mode = "STATIC DEBUG" if self.static_debug else "REAL COORDINATE TRUE PN"
                print(f"[{mode}] t_go={time_to_reach:.1f}s | a_lat={a_lat:+.2f} a_lon={a_lon:.1f} a_z={a_z:+.2f} | "
                    f"R={self.current_roll_rad:+.2f} P={pitch_deg:+.1f}° THR={command_thrust:.3f}")

            q = euler_to_quaternion(self.current_roll_rad, self.current_pitch_rad, target_yaw_abs)

            send_started = time.monotonic()
            self.mavlink_data_handler.send_attitude_target_n(q, self.type_mask, 0.0, 0.0, 0.0, command_thrust)
            send_finished = time.monotonic()
            if self.flight_log is not None and self.flight_log.enabled:
                self.flight_log.record("control", vis_timestamp=vis_timestamp,
                    frame_age_s=time.monotonic() - vis_timestamp,
                    a_lat=a_lat, a_lon=a_lon, a_z=a_z, effective_g=effective_g,
                    unsmoothed_roll_rad=unsmoothed_roll_rad,
                    unsmoothed_pitch_rad=unsmoothed_pitch_rad,
                    pitch_fov_min_rad=pitch_fov_min_rad,
                    commanded_roll_rad=self.current_roll_rad,
                    commanded_pitch_rad=self.current_pitch_rad,
                    commanded_yaw_rad=target_yaw_abs, quaternion=q,
                    calculated_thrust=target_thrust, sent_thrust=command_thrust,
                    hover_thrust=self.BASE_HOVER_THRUST, dt=actual_dt,
                    cycle_start_monotonic=cycle_start,
                    guid_options=8, type_mask=self.type_mask,
                    command_sent=True, decision="sent", control_mode="coordinate",
                    thrust_mode="raw_thrust", timing=dict(timing,
                        controller_started_monotonic=cycle_start,
                        command_send_started_monotonic=send_started,
                        command_send_finished_monotonic=send_finished))

            self.last_loop_time = cycle_start
            self.frames_count += 1
            if self.frames_count % 30 == 0:
                print("DroneControl PS:", 30 / max(1e-6, time.monotonic() - self.loopTime))
                self.loopTime = time.monotonic()

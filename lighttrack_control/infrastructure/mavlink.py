import os
os.environ["MAVLINK20"] = "0"
from pymavlink import mavutil
mavutil.set_dialect("ardupilotmega")
import asyncio
import time
import math
import logging
from lighttrack_control.domain.events import Event
from lighttrack_control.domain.states import SystemState
from lighttrack_control.algorithms.synchronization import AttitudeSynchronizer
from lighttrack_control.algorithms.clock_sync import ClockSync

logger = logging.getLogger(__name__)

class MavlinkAttitudeReader:
    def __init__(self, bus, synchronizer, device="/dev/ttyACM0", baud=921600, *, static_debug=False):
        self.bus = bus
        self.synchronizer = synchronizer
        self.static_debug = static_debug
        self.master = mavutil.mavlink_connection(
            device,
            baud=baud,
            autoreconnect=True,
            source_system=255,
            force_connected=True
        )
        self.time_offset = None
        self.clock_sync = ClockSync()
        self.synchronizer.reset(synchronized=False)
        self._last_timesync_request = float('-inf')
        self._clock_generation = self.clock_sync.generation
        self._last_sync_notice = float('-inf')
        self.is_initialized = False

        self.frames_count = 0
        self.loopTime = time.monotonic()

        self.current_mode_id = None  # Stores the raw integer mode ID (e.g., 20)

        self.script_requested_mode_20 = False
        self._parameter_waiters = {}
        self._mode_waiters = {}
        self._pending_mode_id = None
        self._mode_request_generation = 0
        self._guid_options_value = None
        self._desired_guid_options = None
        self._guid_options_task = None
        self._last_state_event = float("-inf")
        self._autopilot_system = None
        self._autopilot_component = None
        self._parameter_observations = {}
        self.flight_log = None


    def get_hover_throttle(self, connection):
        """
        Requests the MOT_THST_HOVER parameter and returns it in PWM format.
        Example: 0.317 -> 1317
        """
        print("[MAVLink] Requesting hover throttle...")
        connection.mav.param_request_read_send(
            connection.target_system, connection.target_component,
            b'MOT_THST_HOVER',
            -1
        )

        hover_pwm = None
        
        # Wait for the parameter value message
        while hover_pwm is None:
            msg = connection.recv_match(type='PARAM_VALUE', blocking=False)
            if msg.param_id == 'MOT_THST_HOVER':
                hover_val = msg.param_value
                # Convert 0.317 -> 1317
                hover_pwm = int((hover_val * 1000) + 1000)
                print(f"[MAVLink] Hover Value: {hover_val:.3f} -> PWM: {hover_pwm}")
                
                return hover_pwm

    def get_hover_throttle_norm(self, connection, attempts=200, timeout_per_attempt=1.0):
        """
        Requests MOT_THST_HOVER from the autopilot and returns the normalized
        hover throttle (e.g. 0.317).

        Retries the request `attempts` times. Each attempt sends a fresh
        PARAM_REQUEST_READ and waits up to `timeout_per_attempt` seconds for a
        PARAM_VALUE reply. Raises RuntimeError if the parameter is never received.
        """
        for attempt in range(1, attempts + 1):
            print(f"[MAVLink] Requesting hover throttle (attempt {attempt}/{attempts})...")
            connection.mav.param_request_read_send(
                connection.target_system,
                connection.target_component,
                b'MOT_THST_HOVER',
                -1,
            )

            deadline = time.monotonic() + timeout_per_attempt
            while time.monotonic() < deadline:
                remaining = deadline - time.monotonic()
                msg = connection.recv_match(
                    type='PARAM_VALUE',
                    blocking=True,
                    timeout=min(0.2, max(0.01, remaining)),
                )
                if msg is None:
                    continue  # nothing this slice; loop until deadline
                if msg.param_id == 'MOT_THST_HOVER':
                    hover_val = msg.param_value
                    print(f"[MAVLink] Hover Value: {hover_val:.3f}")
                    return hover_val
                # It was some other PARAM_VALUE — keep waiting for ours.

        raise RuntimeError(
            f"MOT_THST_HOVER not received after {attempts} attempts "
            f"({attempts * timeout_per_attempt:.1f}s total)"
        )

    def _target_ids(self):
        return (self._autopilot_system if self._autopilot_system is not None else self.master.target_system,
                self._autopilot_component if self._autopilot_component is not None else self.master.target_component)

    def _learn_autopilot(self, msg):
        """Pin the autopilot source, rather than matching replies to broadcast 0."""
        system = msg.get_srcSystem()
        component = msg.get_srcComponent()
        target_system, target_component = self._target_ids()
        if not system or not component:
            return False
        if target_system not in (0, system) or target_component not in (0, component):
            return False
        autopilot = getattr(msg, "autopilot", None)
        if autopilot is None or autopilot == mavutil.mavlink.MAV_AUTOPILOT_INVALID:
            return False
        if self._autopilot_component is None:
            self._autopilot_system = system
            self._autopilot_component = component
            self.master.target_system = system
            self.master.target_component = component
            logger.info("Autopilot identified: system=%s component=%s", system, component)
        return True

    def _handle_parameter(self, msg):
        name = msg.param_id
        if isinstance(name, bytes):
            name = name.decode("ascii", errors="replace")
        name = name.rstrip("\x00")
        source = (msg.get_srcSystem(), msg.get_srcComponent())
        target = self._target_ids()
        pending = self._parameter_waiters.get(name, ())
        if source != target:
            if pending:
                observation = f"ignored PARAM_VALUE from {source[0]}/{source[1]}, target={target[0]}/{target[1]}"
                self._parameter_observations[name] = observation
                logger.warning("%s: %s", name, observation)
            return
        value = float(msg.param_value)
        if not math.isfinite(value):
            if pending:
                self._parameter_observations[name] = f"non-finite value {value} from {source[0]}/{source[1]}"
            return
        if pending:
            self._parameter_observations[name] = f"value={value} from {source[0]}/{source[1]}"
        if name == "GUID_OPTIONS":
            self._guid_options_value = value
        for future, expected in tuple(self._parameter_waiters.get(name, ())):
            if not future.done() and (expected is None or value == expected):
                future.set_result(value)
                logger.info("Confirmed parameter %s=%s from %s/%s", name, value, *source)
            elif not future.done():
                logger.warning("Parameter %s from %s/%s: received %s, expected %s",
                               name, *source, value, expected)

    async def _await_parameter(self, name, send_request, *, expected=None,
                               attempts=3, timeout_per_attempt=1.0):
        future = asyncio.get_running_loop().create_future()
        waiter = (future, expected)
        if name not in self._parameter_waiters:
            self._parameter_observations.pop(name, None)
        self._parameter_waiters.setdefault(name, []).append(waiter)
        try:
            for _ in range(attempts):
                send_request()
                try:
                    return await asyncio.wait_for(asyncio.shield(future), timeout_per_attempt)
                except asyncio.TimeoutError:
                    pass
            target = self._target_ids()
            last = self._parameter_observations.get(name, "no PARAM_VALUE received")
            raise TimeoutError(
                f"No confirmed value for {name} after {attempts} attempts; "
                f"expected={expected}, target={target[0]}/{target[1]}, last response: {last}")
        finally:
            waiters = self._parameter_waiters[name]
            waiters.remove(waiter)
            if not waiters:
                del self._parameter_waiters[name]
            if not future.done():
                future.cancel()

    async def get_hover_throttle_norm_async(self, attempts=200, timeout_per_attempt=1.0):
        """The telemetry loop remains the sole reader of the MAVLink socket."""
        return await self._await_parameter(
            "MOT_THST_HOVER",
            lambda: self.master.mav.param_request_read_send(
                self.master.target_system, self.master.target_component,
                b"MOT_THST_HOVER", -1),
            attempts=attempts, timeout_per_attempt=timeout_per_attempt,
        )

    def guid_options_confirmed(self, expected):
        return self._desired_guid_options == expected and self._guid_options_value == expected

    def _from_autopilot(self, msg):
        return (self._autopilot_system is not None
                and (msg.get_srcSystem(), msg.get_srcComponent()) == self._target_ids())

    async def _update_sync_status(self, now):
        if (self.clock_sync.last_reply is not None
                and now-self.clock_sync.last_reply > self.clock_sync.MAX_AGE):
            self.clock_sync.invalidate()
        locked = self.clock_sync.locked(now)
        self.synchronizer.time_uncertainty_s = self.clock_sync.uncertainty
        changed_epoch = self._clock_generation != self.clock_sync.generation
        if changed_epoch or locked != self.synchronizer.synchronized:
            self._clock_generation = self.clock_sync.generation
            self.synchronizer.reset(synchronized=locked)
            logger.info('FCU time sync %s: %s', 'locked' if locked else 'unavailable',
                        self.clock_sync.diagnostics(now))
            await self.bus.publish('time_sync_reset', Event(now, 'FCU clock mapping changed'))

    def _request_timesync(self, now):
        interval = .5 if self.clock_sync.locked(now) else .1
        if self._autopilot_system is not None and now-self._last_timesync_request >= interval:
            token = self.clock_sync.request(now)
            self.master.mav.timesync_send(0, token)
            self._last_timesync_request = now

    async def run(self):
        # Set message intervals ONCE upon startup
        def set_stream_rates():
            for msg_id in (30, 33):  # ATTITUDE (30), GLOBAL_POSITION_INT (33)
                self.master.mav.command_long_send(
                    self.master.target_system,
                    self.master.target_component,
                    mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL,
                    0,
                    msg_id,
                    10000,  # 100 Hz (50,000 microseconds)
                    0, 0, 0, 0, 0
                )

        # set_stream_rates()

            # Drain all pending MAVLink packets per tick to keep buffer fresh
        last_stream_request = 0.0
        while True:
            now = time.monotonic()
            self._request_timesync(now)
            await self._update_sync_status(now)
            if (self._autopilot_system is not None and not self.clock_sync.locked(now)
                    and now-self._last_sync_notice >= 5.):
                logger.warning('Waiting for FCU TIMESYNC; guidance remains in FLIGHT recovery: %s',
                               self.clock_sync.diagnostics(now))
                self._last_sync_notice = now
            # Re-arm every 5 s (cheap, idempotent) AND immediately if we ever see
            # an empty history after being connected.
            if now - last_stream_request > 5.0:
                set_stream_rates()
                last_stream_request = now
            while True:
                    
                msg = self.master.recv_match(blocking=False)
                if not msg:
                    break
                    
                msg_type = msg.get_type()
                received = time.monotonic()
                
                # 1. Parse Attitude Messages
                if msg_type == 'PARAM_VALUE':
                    self._handle_parameter(msg)
                elif msg_type == 'TIMESYNC' and self._from_autopilot(msg):
                    if msg.tc1 == 0:
                        self.master.mav.timesync_send(int(received*1e9), msg.ts1)
                    else:
                        accepted = self.clock_sync.observe(msg.ts1, msg.tc1, received)
                        await self._update_sync_status(received)
                        if self.flight_log is not None and self.flight_log.enabled:
                            self.flight_log.record('time_sync', accepted=accepted,
                                **self.clock_sync.diagnostics(received))
                elif msg_type == 'ATTITUDE':
                    if not self._from_autopilot(msg):
                        continue
                    data = (msg.roll, msg.pitch, msg.yaw, msg.rollspeed, msg.pitchspeed, msg.yawspeed)
                    if not all(math.isfinite(value) for value in data):
                        continue
                    if not self.is_initialized:
                        self.is_initialized = True
                        print("[MAVLink] Connection confirmed, telemetry streaming live!")
                        await self.bus.publish("mavlink_initialized", Event(time.monotonic(), True))
                    
                    sync_timestamp = self.get_sync_time(msg.time_boot_ms, received)
                    await self._update_sync_status(received)
                    trusted = sync_timestamp is not None
                    if not trusted and self.synchronizer.synchronized:
                        continue
                    timestamp = sync_timestamp if trusted else received
                    if not self.synchronizer.add_sample(timestamp, data):
                        continue
                    metadata = dict(received_monotonic=received,
                        clock_synchronized=trusted, clock_epoch=self.synchronizer.epoch,
                        clock_sync=self.clock_sync.diagnostics(received))
                    if self.flight_log is not None and self.flight_log.enabled:
                        self.flight_log.record("telemetry", imu_timestamp=timestamp,
                            time_boot_ms=msg.time_boot_ms, time_offset=self.time_offset,
                            attitude_and_rates=data, **metadata)
                    
                    asyncio.create_task(
                        self.bus.publish("imu_data", Event(timestamp, data, metadata))
                    )
                    self.frames_count += 1
                    if self.frames_count % 100 == 0:
                        print("Attitude UPDATE:", 100 / (time.monotonic() - self.loopTime))
                        self.loopTime = time.monotonic()
                
                # 2. Parse Heartbeats for Current Flight Mode
                elif msg_type == 'HEARTBEAT':
                    if self._learn_autopilot(msg):
                        if self.flight_log is not None:
                            # MAV_MODE_FLAG_SAFETY_ARMED = 128; GCS heartbeats never reach here.
                            self.flight_log.set_armed(bool(getattr(msg, 'base_mode', 0) & 128),
                                timestamp=time.monotonic(), mode_id=msg.custom_mode)
                        self.current_mode_id = msg.custom_mode
                        for future in tuple(self._mode_waiters.get(self.current_mode_id, ())):
                            if not future.done():
                                future.set_result(self.current_mode_id)
                        if (self.current_mode_id != 20 and self.script_requested_mode_20
                                and self._pending_mode_id != 20):
                            self.script_requested_mode_20 = False
                            await self.bus.publish("script_requested_mode_20",
                                                   Event(time.monotonic(), False))
                        asyncio.create_task(
                            self.bus.publish("current_mode_id", Event(time.monotonic(), self.current_mode_id))
                        )

                # 3. Parse Global Position Estimates
                elif msg_type == 'GLOBAL_POSITION_INT':
                    if not self._from_autopilot(msg):
                        continue
                    alt = msg.relative_alt / 1000.0
                    asyncio.create_task(
                        self.bus.publish("current_alt", Event(time.monotonic(), alt))
                    )
            await asyncio.sleep(0.001)

    def send_attitude_target(self, q, yaw_rate, throttle, type_mask):
        time_boot_ms = int(time.time() * 1000) & 0xFFFFFFFF
        self.master.mav.set_attitude_target_send(
            time_boot_ms,
            self.master.target_system,
            self.master.target_component,
            type_mask,      # Corrected: 3 (ignore roll & pitch rates)
            q,              # Attitude used for pitch/roll
            0.0, 0.0, yaw_rate,            # body_roll_rate (ignored due to type_mask bit 1) body_pitch_rate (ignored due to type_mask bit 2) body_yaw_rate (USED - type_mask bit 4 = 0)
            throttle        # thrust (USED - type_mask bit 64 = 0)
        )

    def send_attitude_target_n(self, q, type_mask, rollrate, pitchrate, yawrate, thrust):
        self.master.mav.set_attitude_target_send(
                        0, self.master.target_system, self.master.target_component,
                        type_mask, q,
                        rollrate, pitchrate, yawrate,
                        thrust)
    
    async def _set_mode_confirmed(self, mode_id, attempts=3, timeout_per_attempt=1.0):
        future = asyncio.get_running_loop().create_future()
        self._mode_waiters.setdefault(mode_id, []).append(future)
        try:
            for _ in range(attempts):
                self.master.set_mode(mode_id)
                try:
                    await asyncio.wait_for(asyncio.shield(future), timeout_per_attempt)
                    return
                except asyncio.TimeoutError:
                    pass
            raise TimeoutError(f"Flight mode {mode_id} was not confirmed by heartbeat")
        finally:
            waiters = self._mode_waiters[mode_id]
            waiters.remove(future)
            if not waiters:
                del self._mode_waiters[mode_id]
            if not future.done():
                future.cancel()

    async def set_mode(self, mode):
        await self.set_mode_id(self.master.mode_mapping()[mode])

    async def set_mode_id(self, mode_id: int) -> None:
        if self.master is None:
            raise RuntimeError("MAVLink master not initialised")
        self._mode_request_generation += 1
        generation = self._mode_request_generation
        self._pending_mode_id = mode_id
        self.script_requested_mode_20 = mode_id == 20
        try:
            await self.bus.publish("script_requested_mode_20",
                                   Event(time.monotonic(), self.script_requested_mode_20))
            await self._set_mode_confirmed(mode_id)
            print(f"[MAVLink] Mode confirmed: {mode_id}")
        except BaseException:
            if generation == self._mode_request_generation:
                self.script_requested_mode_20 = False
                await self.bus.publish("script_requested_mode_20", Event(time.monotonic(), False))
            raise
        finally:
            if generation == self._mode_request_generation:
                self._pending_mode_id = None

    async def on_state_changed(self, event: Event):
        if event.timestamp < self._last_state_event:
            return
        self._last_state_event = event.timestamp
        options = 8 if (event.data == SystemState.COORDINATE
                        or (event.data == SystemState.FLIGHT and self.static_debug)) else 0
        await self._set_guid_options(options)

    async def restore_guid_options(self):
        """Restore climb-rate semantics on shutdown, including static tests."""
        self._last_state_event = time.monotonic()
        await self._set_guid_options(0)

    async def _set_guid_options(self, options):
        self._desired_guid_options = options
        if self._guid_options_task is not None and self._guid_options_task is not asyncio.current_task():
            self._guid_options_task.cancel()
        self._guid_options_task = asyncio.current_task()
        self._guid_options_value = None
        try:
            await self._await_parameter(
                "GUID_OPTIONS", lambda: self.change_guid_opt(options), expected=options,
            )
        finally:
            if self._guid_options_task is asyncio.current_task():
                self._guid_options_task = None

    def change_guid_opt(self, guid_opt):
        self.master.mav.param_set_send(
            self.master.target_system, 
            self.master.target_component, 
            b"GUID_OPTIONS",
            guid_opt,  # 0 alt hold-ish, 8 pure thrust
            mavutil.mavlink.MAV_PARAM_TYPE_INT32
        )
        # Explicit readback also covers a dropped response to PARAM_SET. The
        # waiter still requires the actual returned value to match the request.
        self.master.mav.param_request_read_send(
            self.master.target_system, self.master.target_component, b"GUID_OPTIONS", -1)
        logger.info("Requested GUID_OPTIONS=%s on %s/%s; awaiting confirmation",
                    guid_opt, *self._target_ids())

    def get_sync_time(self, mav_boot_ms, received=None):
        received = time.monotonic() if received is None else received
        boot = self.clock_sync.boot_seconds(mav_boot_ms, received)
        self.time_offset = self.clock_sync.offset
        return self.clock_sync.map_time(boot, received)

    def close(self):
        self.master.close()

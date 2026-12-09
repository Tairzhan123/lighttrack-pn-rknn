import time
from lighttrack_control.domain.events import Event, Track2ControlPayload
from lighttrack_control.domain.states import SystemState
from lighttrack_control.domain.validation import valid_tracking_state, finite_number

class StatesHandler:
    def __init__(self, bus, stable_frame_threshold=30, max_unready_frames=5):
        self.bus = bus
        self.current_state = SystemState.INITIALIZATION
        self.stable_frame_threshold = stable_frame_threshold
        self.max_unready_frames = max(1, int(max_unready_frames))
        self._unready_streak = 0
        
        # --- NEW: Module Initialization Checklist ---
        self.required_modules = {
            "camera": False,
            "tracker": False,
            "nn_detector": False,
            "mavlink": False,
            "controller": False
        }
        
        # Health monitors
        self.consecutive_tracked_frames = 0
        self.last_telemetry_time = 0
        self.last_frame_time = 0
        self.is_tracking_active = False
        self._last_tracking_event = float("-inf")
        self._tracking_started_at = float("-inf")
        self._last_phase_event = float("-inf")
        self._recovery_started_at = float("-inf")
        self.script_requested_mode_20 = True

        self.current_mode_id = 0

        self.phase_latch = False

        self.target_system_state = SystemState.FLIGHT

        print(f"[StateManager] Initialized in state: {self.current_state.name}")

    async def transition_to(self, new_state: SystemState):
        if self.current_state != new_state:
            timestamp = time.monotonic()
            if new_state == SystemState.FLIGHT:
                self._recovery_started_at = timestamp
                self.consecutive_tracked_frames = 0
                self._unready_streak = 0
                self.target_system_state = SystemState.FLIGHT
            elif new_state in (SystemState.COORDINATE, SystemState.AZIMUTH_FLIGHT):
                self._unready_streak = 0
            print(f"[StateManager] TRANSITION: {self.current_state.name} -> {new_state.name}")
            self.current_state = new_state
            await self.bus.publish("state_changed", Event(timestamp, new_state))

    async def _check_ready_for_flight(self):
        """Internal helper to evaluate if all systems are GO"""
        if self.current_state != SystemState.INITIALIZATION:
            return

        all_ready = all(self.required_modules.values())
        if all_ready:
            print("[StateManager] All modules successfully initialized. Ready for takeoff.")
            await self.transition_to(SystemState.FLIGHT)
        else:
            # Optional: print what we are still waiting for
            waiting_for = [k for k, v in self.required_modules.items() if not v]
            print(f"[StateManager] Initialization pending. Still waiting for: {waiting_for}")

    async def on_frame_received(self, event: Event):
        self.last_frame_time = time.monotonic()
        
        if self.current_state == SystemState.INITIALIZATION:
            # Mark camera pipeline as ready
            if not self.required_modules["camera"]:
                self.required_modules["camera"] = True
                print("[StateManager] Camera pipeline reporting ONLINE.")
                await self._check_ready_for_flight()

    async def on_tracker_initialized(self, event: Event):
        # Your previous implementation assigned event.data. Let's adapt it to check standard flags.
        if self.current_state == SystemState.INITIALIZATION:
            self.required_modules["tracker"] = True
            print("[StateManager] Tracker module reporting ONLINE.")
            await self._check_ready_for_flight()

    async def on_nn_initialized(self, event: Event):
        if self.current_state == SystemState.INITIALIZATION:
            self.required_modules["nn_detector"] = True
            print("[StateManager] Neural Network module reporting ONLINE.")
            await self._check_ready_for_flight()

    async def on_mavlink_initialized(self, event: Event):
        if self.current_state == SystemState.INITIALIZATION:
            self.required_modules["mavlink"] = True
            print("[StateManager] MAVLink/Telemetry reporting ONLINE.")
            await self._check_ready_for_flight()

    async def on_controller_initialized(self, event: Event):
        if self.current_state == SystemState.INITIALIZATION:
            self.required_modules["controller"] = True
            print("[StateManager] CONTROLLER reporting ONLINE.")
            await self._check_ready_for_flight()

    # --- Rest of your remaining tracking methods stay exactly the same ---
    async def on_tracking_start(self, event: Event):
        if event.timestamp <= self._last_tracking_event:
            return
        self._last_tracking_event = event.timestamp
        self._tracking_started_at = event.timestamp
        self.is_tracking_active = True
        self.consecutive_tracked_frames = 0
        self._unready_streak = 0

        self.phase_latch = False
        self.target_system_state = SystemState.FLIGHT
        if self.current_state in (SystemState.COORDINATE, SystemState.AZIMUTH_FLIGHT):
            await self.transition_to(SystemState.FLIGHT)

    async def on_tracking_stop(self, event: Event):
        if event.timestamp < self._last_tracking_event:
            return
        self._last_tracking_event = event.timestamp
        self.is_tracking_active = False
        self.consecutive_tracked_frames = 0
        self._unready_streak = 0
        self.phase_latch = False
        self.target_system_state = SystemState.FLIGHT
        if self.current_state == SystemState.ENGAGE or self.current_state == SystemState.AZIMUTH_FLIGHT:
            await self.transition_to(SystemState.FLIGHT)

    async def on_tracking_anomaly(self, event: Event):
        """Resets the stability streak instantly if control detects an EKF breakdown"""
        if (not self.is_tracking_active or not finite_number(event.timestamp)
                or event.timestamp < max(self._tracking_started_at, self._recovery_started_at)):
            return
        if self.consecutive_tracked_frames > 0 or self.current_state in (
                SystemState.FLIGHT, SystemState.COORDINATE, SystemState.AZIMUTH_FLIGHT):
            print(f"[StateManager] Stability streak broken by anomaly: {event.data}")
            self.consecutive_tracked_frames = 0
            # State entry resets the estimator. An anomaly during acquisition
            # needs the same reset without restarting the tracker/selected ROI.
            if self.current_state == SystemState.FLIGHT:
                self._recovery_started_at = time.monotonic()
                await self.bus.publish("ekf_force_reset",
                    Event(self._recovery_started_at, event.data))
            if self.current_state == SystemState.AZIMUTH_FLIGHT:
                print("refreshing azimuth anchor: Lighttrack Unsure")
                await self.bus.publish("force_update_anchor", Event(time.monotonic(), True))
            if self.current_state == SystemState.ENGAGE or self.current_state == SystemState.AZIMUTH_FLIGHT:
                await self.transition_to(SystemState.FLIGHT)

    async def on_script_requested_mode_20(self, event: Event):
        self.script_requested_mode_20 = event.data

    async def on_current_mode_id_received(self, event: Event):
        self.current_mode_id = event.data

    async def on_terminal_phase_latched(self, event: Event):
        if (not self.is_tracking_active or not finite_number(event.timestamp)
                or event.timestamp < self._last_tracking_event
                or event.timestamp < self._last_phase_event):
            return
        self._last_phase_event = event.timestamp
        print("Phase_State")
        self.phase_latch = event.data
        if self.phase_latch:
            self.target_system_state = SystemState.FLIGHT

    async def on_frame_tracked(self, event: Track2ControlPayload):

        if (not self.is_tracking_active
                or event.timestamp < max(self._tracking_started_at, self._recovery_started_at)):
            return
        if not valid_tracking_state(event.state, for_control=True):
            health = event.state.get('tracking_health') if isinstance(event.state, dict) else None
            guarded = isinstance(health, dict)
            requires_reselection = guarded and bool(health.get('requires_reselection'))
            status = health.get('status') if guarded else None
            if self.current_state in (SystemState.COORDINATE, SystemState.AZIMUTH_FLIGHT):
                # A partial edge box still supplies a valid bearing angle; do not abort
                # engagement while confidence and center remain valid.
                if (
                    guarded
                    and not requires_reselection
                    and health.get('measurement_valid', False)
                    and status == 'partial'
                    and finite_number(event.state.get('cls_score'))
                    and float(event.state['cls_score']) >= 0.7
                ):
                    self._unready_streak = 0
                    return
                self._unready_streak += 1
                if requires_reselection or self._unready_streak >= self.max_unready_frames:
                    self.consecutive_tracked_frames = 0
                    self._unready_streak = 0
                    await self.transition_to(SystemState.FLIGHT)
                return
            if requires_reselection or status == 'lost':
                self.consecutive_tracked_frames = 0
            else:
                self.consecutive_tracked_frames = max(0, self.consecutive_tracked_frames - 5)
            return

        self._unready_streak = 0

        if not self.phase_latch:
            if self.current_mode_id == 20 and not self.script_requested_mode_20:
                self.target_system_state = SystemState.AZIMUTH_FLIGHT
            else:
                self.target_system_state = SystemState.ENGAGE


        state_dict = event.state
        tracker_confidence = float(state_dict['cls_score'])
        target_sz = state_dict['target_sz']

        if tracker_confidence < 0.7:
            # Drop the counter or decay it! A hard reset prevents engaging on fading locks.
            self.consecutive_tracked_frames = max(0, self.consecutive_tracked_frames - 5) 
            return

        w, h = target_sz
        if w < 4 or h < 4 or w > 800 or h > 600:
            self.consecutive_tracked_frames = 0
            return
        
        self.consecutive_tracked_frames += 1
        if self.current_state == SystemState.FLIGHT:
            if self.consecutive_tracked_frames >= self.stable_frame_threshold:
                print(f"[StateManager] Target stable for {self.consecutive_tracked_frames} frames. Triggering {self.target_system_state}!")
                await self.transition_to(self.target_system_state)

    def handle_anomaly(self, description: str):
        print(f"[StateManager] ANOMALY DETECTED: {description}. Dropping to FLIGHT mode.")
        self.consecutive_tracked_frames = 0
        import asyncio
        asyncio.create_task(self.transition_to(SystemState.FLIGHT))

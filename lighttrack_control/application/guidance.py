"""Thin EventBus adapter around ProportionalNavigationLaw (subscribes to state_changed & estimation_data)."""

import logging
import time

from lighttrack_control.algorithms.guidance_law import ProportionalNavigationLaw
from lighttrack_control.domain.events import Event
from lighttrack_control.domain.states import SystemState

logger = logging.getLogger(__name__)


class CoordinatedNavigationHandler:
    def __init__(self, bus, N_lat=3.0, N_vert=3.0, *, law=None, pn_config=None):
        self.bus = bus
        self.flight_log = None
        if law is not None:
            self.law = law
        elif pn_config is not None:
            self.law = ProportionalNavigationLaw(config=pn_config)
        else:
            self.law = ProportionalNavigationLaw(n_lat=N_lat, n_vert=N_vert)
        self.current_system_state = None
        self._last_state_event = float("-inf")
        self.frames_count = 0
        self.loopTime = time.monotonic()

    @property
    def smoothed_a_lon(self):
        return self.law.smoothed_a_lon

    @property
    def smoothed_a_z(self):
        return self.law.smoothed_a_z

    @property
    def smoothed_t_go(self):
        return self.law.smoothed_t_go

    def _reset_guidance(self):
        self.law.reset()
        self.frames_count = 0
        self.loopTime = time.monotonic()

    async def on_state_changed(self, event: Event):
        if event.timestamp < self._last_state_event:
            return
        self._last_state_event = event.timestamp
        if event.data != self.current_system_state:
            self._reset_guidance()
        self.current_system_state = event.data

    async def compute_acceleration(self, event: Event):
        if self.current_system_state != SystemState.COORDINATE:
            return
        data = event.data
        if not isinstance(data, dict):
            return
        timestamp = data.get("vis_timestamp")
        if timestamp is None or timestamp < self._last_state_event:
            return

        now = time.monotonic()
        if self.frames_count == 0:
            self.loopTime = now

        result = self.law.compute(
            now=now,
            lambda_dot_yaw=data.get("lambda_dot_yaw"),
            lambda_dot_pitch=data.get("lambda_dot_pitch"),
            vc_estimate=data.get("Vc_estimate"),
            smoothed_scale=data.get("smoothed_scale"),
            scale_rate=data.get("scale_rate"),
            scale_valid=data.get("scale_valid", True),
        )

        guidance_payload = {
            "vis_timestamp": timestamp,
            "a_lat": result["a_lat"],
            "smoothed_a_lon": result["smoothed_a_lon"],
            "a_z": result["a_z"],
            "cx": data.get("vis_cx"),
            "cy": data.get("vis_cy"),
            "target_height": data.get("target_height"),
            "measured_pitch_rel": data.get("measured_pitch_rel"),
            "smoothed_scale": data.get("smoothed_scale"),
            "scale_valid": data.get("scale_valid", True),
            "drone_yaw": data.get("drone_yaw"),
            "drone_pitch": data.get("drone_pitch"),
            "drone_roll": data.get("drone_roll", 0.0),
            "t_go": result["t_go"],
            "cam_fx": data.get("cam_fx"),
            "cam_fy": data.get("cam_fy"),
            "cam_cx": data.get("cam_cx"),
            "cam_cy": data.get("cam_cy"),
            "timing": dict(data.get("timing", {}), guidance_finished_monotonic=time.monotonic()),
        }

        if self.flight_log is not None and self.flight_log.enabled:
            self.flight_log.record(
                "guidance",
                **guidance_payload,
                lambda_dot_yaw=data.get("lambda_dot_yaw"),
                lambda_dot_pitch=data.get("lambda_dot_pitch"),
                Vc_estimate=data.get("Vc_estimate"),
                scale_rate=data.get("scale_rate"),
                raw_a_z=result["raw_a_z"],
                target_a_lon=result["target_a_lon"],
                drag_comp=result["drag_comp"],
                dt_loop=result["dt_loop"],
                frame_age_s=time.monotonic() - timestamp,
            )

        await self.bus.publish("guidance_data", Event(time.monotonic(), guidance_payload))
        self.frames_count += 1
        if self.frames_count % 30 == 0:
            elapsed = max(1e-6, time.monotonic() - self.loopTime)
            logger.debug("Guidance PS: %.1f", 30.0 / elapsed)
            self.loopTime = time.monotonic()

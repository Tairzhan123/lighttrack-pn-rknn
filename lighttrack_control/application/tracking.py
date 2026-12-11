"""Single-owner RKNN inference with a bounded latest-frame handoff."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import time
import logging

import numpy as np
from lighttrack_control.infrastructure.inference.lighttrack import Lighttrack
from lighttrack_control.domain.events import Event, Track2ControlPayload
from lighttrack_control.domain.validation import VISION_TIMEOUT


@dataclass(frozen=True)
class _BoxSnapshot:
    id: int
    n_coasts: int
    box: tuple

    def k_coords_float(self):
        return self.box


class TrackingManager:
    def __init__(
        self,
        bus,
        model_z_path,
        model_x_path,
        streamer,
        synchronizer,
        width=1280,
        height=720,
        camera_model=None,
        tracker_guard_config=None,
        image_ops=None,
        hardware_config=None,
        tracker_policy_config=None,
    ):
        self.image_ops = image_ops
        even = 1 if hardware_config is None else hardware_config.tracker_even
        exemplar_size = 0 if hardware_config is None else hardware_config.tracker_exemplar_size
        input_rgb = False if hardware_config is None else hardware_config.tracker_input_rgb
        input_uint8 = False if hardware_config is None else hardware_config.tracker_input_uint8
        z_core_mask = "NPU_CORE_1" if hardware_config is None else hardware_config.tracker_z_core_mask
        x_core_mask = "NPU_CORE_0" if hardware_config is None else hardware_config.tracker_x_core_mask
        emit_debug_crops = False if hardware_config is None else hardware_config.emit_debug_crops
        self.siam_tracker = Lighttrack(
            even=even,
            exemplar_size=exemplar_size,
            model_expects_rgb=input_rgb,
            model_expects_uint8=input_uint8,
            model_z_path=model_z_path,
            model_x_path=model_x_path,
            bus=bus,
            camera_model=camera_model,
            image_ops=image_ops,
            z_core_mask=z_core_mask,
            x_core_mask=x_core_mask,
            emit_debug_crops=emit_debug_crops,
            policy=tracker_policy_config,
        )
        self._guard_enabled = tracker_guard_config is not None and tracker_guard_config.enabled
        if self._guard_enabled:
            from lighttrack_control.experimental.tracker_guard import GuardedTracker
            self.siam_tracker.box_guard = GuardedTracker(tracker_guard_config)
            logging.getLogger(__name__).warning(
                'Experimental tracker guard ENABLED; template updates frozen; thresholds=%s',
                tracker_guard_config)
        self.bus, self.streamer, self.synchronizer = bus, streamer, synchronizer
        self.flight_log = None
        self.img_w, self.img_h = width, height
        self.y_fraction = .6
        self.current_mode_id = None
        self.tracking_active = self.engagement_tracking = False
        self.roi_initialized = self.need_force_reset_anchor = False
        self.roi = self.state = self.rgb_im = None
        self.frame_num = 0
        self._generation = 0
        self._last_tracking_event = float('-inf')
        self._pending = None
        self._draining = False
        self._closed = False
        self._dropped_frames = 0
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='lighttrack')
        self._worker_state = None
        self._worker_generation = None
        self._worker_epoch = None
        self._worker_pinned = False

    async def on_tracking_start(self, event):
        if event.timestamp <= self._last_tracking_event or self._closed:
            return
        self._last_tracking_event = event.timestamp
        self._generation += 1
        self._pending = None
        self.tracking_active = self.engagement_tracking = True
        self.roi = tuple(event.data)
        self.state = None
        self.roi_initialized = self.need_force_reset_anchor = False
        self.frame_num = 0

    async def on_tracking_stop(self, event):
        if event.timestamp < self._last_tracking_event:
            return
        self._last_tracking_event = event.timestamp
        self._generation += 1
        self._pending = None
        self.tracking_active = self.engagement_tracking = False
        self.roi = self.state = None
        self.roi_initialized = self.need_force_reset_anchor = False
        self.frame_num = 0

    async def on_force_update_anchor(self, event):
        if event.data is not True or self._closed:
            return
        if self._guard_enabled and self.tracking_active:
            # Automatic refresh must not replace a selected/lost target with
            # the center of the image. Only a new tracking_start can reselect.
            return
        self._generation += 1
        self._pending = None
        anchor_w, anchor_h = 128.0, 128.0
        # roi is stored as top-left (x, y, w, h) matching _infer().
        self.roi = (
            self.img_w / 2.0 - anchor_w / 2.0,
            self.img_h * self.y_fraction - anchor_h / 2.0,
            anchor_w,
            anchor_h,
        )
        self.tracking_active = True
        self.roi_initialized = False
        self.need_force_reset_anchor = False
        self.frame_num = 0

    def _infer(self, frame, timestamp, roi, generation, snapshot):
        """Only this executor accesses native tracker state and RKNN models."""
        if not self._worker_pinned:
            self._worker_pinned = True
            try:
                import os
                if hasattr(os, "sched_setaffinity") and (os.cpu_count() or 0) >= 8:
                    # Keep NPU inference + postprocess on Cortex-A76 big cores (RK3588 cpu4-7).
                    os.sched_setaffinity(0, {4, 5, 6, 7})
            except OSError:
                pass
        started = time.monotonic()
        if self._worker_generation != generation:
            x, y, w, h = roi
            self._worker_state = self.siam_tracker.init(
                frame,
                np.array([x + w / 2.0, y + h / 2.0]),
                np.array([w, h]),
                timestamp,
                input_is_bgr=True,
            )
            self._worker_generation = generation
            self._worker_epoch = snapshot.epoch
        else:
            if self._worker_epoch != snapshot.epoch:
                self._worker_state["prev_att"] = None
                self.siam_tracker.last_timestamp = timestamp
                guard = getattr(self.siam_tracker, "box_guard", None)
                if guard is not None:
                    if hasattr(guard, "on_clock_epoch_changed"):
                        guard.on_clock_epoch_changed(timestamp)
                    else:
                        guard.invalidate("clock_epoch_changed")
            self._worker_epoch = snapshot.epoch
            self._worker_state = self.siam_tracker.track(
                self._worker_state, frame, timestamp, snapshot, input_is_bgr=True
            )

        state = self._worker_state
        # Publish values, never mutable native tracks or the worker's state dict.
        result = {}
        for key in (
            "target_pos",
            "target_sz",
            "cls_score",
            "tracker_status",
            "neural_target_pos",
            "neural_target_sz",
            "egomotion_offset",
            "anchor_img",
            "track_crop",
            "tracking_anomaly",
            "tracking_health",
            "guard_candidate_box",
            "guard_kalman_candidate_box",
            "peak_separation",
            "alternative_peak",
            "recovery_scan",
            "active_template_index",
            "anchor_similarity",
        ):
            if key in state:
                value = state[key]
                result[key] = value.copy() if isinstance(value, (np.ndarray, dict)) else value
        result["kalman_boxes"] = tuple(
            _BoxSnapshot(t.id, t.n_coasts, tuple(t.k_coords_float()))
            for t in state.get("kalman_boxes", ())
        )
        result["_inference_timing"] = dict(
            inference_started_monotonic=started,
            inference_finished_monotonic=time.monotonic(),
        )
        return result

    async def _reject_frame(self, event, reason):
        self.streamer.push_to_pipeline(event.data, timestamp=event.timestamp, tracking=self.tracking_active)
        if self.flight_log is not None and self.flight_log.enabled:
            self.flight_log.record('tracking_rejected', vis_timestamp=event.timestamp,
                reason=reason, timing=event.metadata)
        await self.bus.publish('tracking_anomaly', Event(time.monotonic(), reason))

    async def _attitude_snapshot(self, timestamp, generation):
        loop = asyncio.get_running_loop()
        deadline = loop.time()+.030
        while self.tracking_active and generation == self._generation:
            snapshot = self.synchronizer.snapshot()
            if not snapshot.synchronized:
                return None
            if snapshot.get_interpolated_at_time(timestamp) is not None:
                return snapshot
            if loop.time() >= deadline:
                return None
            await asyncio.sleep(.001)
        return None

    async def track(self, event):
        if self._closed or not self.tracking_active or event.timestamp < self._last_tracking_event:
            return
        if not event.metadata.get('timestamp_valid', True):
            await self._reject_frame(event, 'Invalid camera timestamp')
            return
        if self._pending is not None:
            self._dropped_frames += 1
        self._pending = event
        if self._draining:
            return
        self._draining = True
        loop = asyncio.get_running_loop()
        try:
            while self._pending is not None and self.tracking_active and not self._closed:
                frame = self._pending
                self._pending = None
                generation = self._generation
                if not 0 <= time.monotonic()-frame.timestamp <= VISION_TIMEOUT:
                    continue
                snapshot = await self._attitude_snapshot(frame.timestamp, generation)
                if snapshot is None:
                    if generation == self._generation and self.tracking_active:
                        await self._reject_frame(frame, 'No synchronized attitude for frame')
                    continue
                if generation != self._generation or self.roi is None:
                    continue
                started = time.monotonic()
                inference = loop.run_in_executor(self._executor, self._infer, frame.data,
                    frame.timestamp, self.roi, generation, snapshot)
                try:
                    state = await asyncio.shield(inference)
                except asyncio.CancelledError as cancelled:
                    # A cancelled coroutine does not cancel native inference.
                    try:
                        await inference
                    finally:
                        raise cancelled
                finished = time.monotonic()
                if (generation != self._generation or not self.tracking_active
                        or snapshot.epoch != self.synchronizer.epoch
                        or not self.synchronizer.synchronized):
                    continue
                self.state = state
                self.roi_initialized = True
                self.frame_num += 1
                metadata = dict(frame.metadata, tracking_generation=generation,
                    clock_epoch=snapshot.epoch, tracker_started_monotonic=started,
                    clock_uncertainty_s=getattr(snapshot, 'time_uncertainty_s', None),
                    tracker_finished_monotonic=finished, dropped_tracker_frames=self._dropped_frames)
                metadata.update(state.pop('_inference_timing', {}))
                if self.flight_log is not None and self.flight_log.enabled:
                    self.flight_log.record('tracking', vis_timestamp=frame.timestamp, **metadata,
                        neural_center=state.get('neural_target_pos'),
                        neural_size=state.get('neural_target_sz'),
                        tracker_output_center=state.get('target_pos'), target_size=state.get('target_sz'),
                        confidence=state.get('cls_score'), egomotion_offset=state.get('egomotion_offset'),
                        camera_width=self.img_w, camera_height=self.img_h,
                        tracking_health=state.get('tracking_health'),
                        guard_kalman_candidate_box=state.get('guard_kalman_candidate_box'),
                        kalman_tracks=[dict(id=t.id,coasts=t.n_coasts,box=t.k_coords_float())
                                       for t in state.get('kalman_boxes',())])
                anomaly = state.pop('tracking_anomaly', None)
                if anomaly:
                    await self.bus.publish('tracking_anomaly', Event(finished, anomaly))
                await self.bus.publish('frame_tracked', Track2ControlPayload(
                    frame.timestamp, frame.data, state, metadata))
        finally:
            self._draining = False

    def close(self):
        if self._closed:
            return
        self._closed = True
        self._pending = None
        self._executor.shutdown(wait=True)
        self.siam_tracker.close()

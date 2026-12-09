import math
from lighttrack_control.domain.events import Event, Track2ControlPayload
import numpy as np
from lighttrack_control.domain.states import SystemState
from lighttrack_control.domain.validation import VISION_TIMEOUT, valid_tracking_state, finite_number
import time

import asyncio
import json
from lighttrack_control.infrastructure.udp import send_json_to_server

from lighttrack_control.infrastructure.calibration import load_calibration
from lighttrack_control.algorithms.filters import ContinuousEKF, PixelScaleEKF
from lighttrack_control.domain.geometry import roll_leveled_angles
from lighttrack_control.algorithms.camera import CameraModel
from lighttrack_control.visualization.overlays import EstimationOverlay


class EventDrivenEstimator:
    def __init__(self, synchronizer, streamer, mavlink_reader, udp_ip, det_nn_port, bus,
                 calibration_path="camera.yaml", width=1280, height=720, static_debug=False,
                 camera_model=None,image_ops=None):
        self.streamer = streamer
        self.bus = bus
        self.flight_log = None
        self.synchronizer = synchronizer
        self.mavlink_data_handler = mavlink_reader

        # Camera intrinsics
        self.cam_width = width
        self.cam_height = height
        self.renderer = EstimationOverlay(static_debug=static_debug,image_ops=image_ops)

        self.camera_model = camera_model or CameraModel.from_calibration(
            load_calibration(calibration_path), width, height)
        if (self.camera_model.width, self.camera_model.height) != (width, height):
            raise ValueError('Camera calibration dimensions do not match runtime image')
        self.cam_fx, self.cam_fy = self.camera_model.fx, self.camera_model.fy
        self.cam_cx, self.cam_cy = self.camera_model.cx, self.camera_model.cy
        self.dist_coeffs = self.camera_model.coefficients
        self.K = self.camera_model.matrix

        print(f"[Estimator] Calibrated intrinsics @ {self.cam_width}x{self.cam_height}: "
              f"fx={self.cam_fx:.2f} fy={self.cam_fy:.2f} "
              f"cx={self.cam_cx:.2f} cy={self.cam_cy:.2f}")
        
        # EKFs (R=0.0005 rad^2 => sigma~1.3 deg, Q=0.05 rad^2/s^3 => tau~0.32s)
        self.kf_yaw = ContinuousEKF(process_noise=0.05, measurement_noise=0.0005)
        self.kf_pitch = ContinuousEKF(process_noise=0.05, measurement_noise=0.0005)
        self.pixel_ekf = PixelScaleEKF(process_noise=20.0)
        
        self.last_imu_time = None
        self.last_vision_time = None
        self.target_ever_acquired = False
        self.last_valid_vision_time = 0.0
        self.synchronizer = synchronizer

        self.siam_state = None

        self.current_system_state = None

        self.smoothed_scale = 1.0
        self.Vc = 0.0
        self.scale_rate = 0.0
        self.lambda_dot_yaw_inertial = 0.0
        self.lambda_dot_pitch_inertial = 0.0

        self.interpolated2draw = None
        self.undistorted_box_offsets = None

        self.current_alt = None
        self.is_tracking = False
        self._last_tracking_event = float("-inf")
        self._tracking_started_at = float("-inf")
        self._last_state_event = float("-inf")
        self._estimation_generation = 0
        self._estimation_started_at = float("-inf")
        self._vision_lock = asyncio.Lock()
        self._imu_updated = asyncio.Event()

        self.nsu_ip = udp_ip
        self.nsu_nn_port = det_nn_port


    async def on_state_changed(self, event: Event):
        """Listens for global state changes broadcasted by StatesHandler"""
        if event.timestamp < max(self._last_state_event, self._last_tracking_event):
            return
        self._last_state_event = event.timestamp
        if event.data == SystemState.FLIGHT and event.data != self.current_system_state:
            self._reset_estimation(event.timestamp, 'FLIGHT recovery')
        self.current_system_state = event.data
        print(f"[Control] Operational mode updated to: {self.current_system_state.name}")

    async def on_current_alt(self, event: Event):
        self.current_alt = event.data

    async def on_imu_data(self, event: Event):
        """
        Fired directly by your MAVLink handler / Attitude routing event.
        Advances the EKF prediction steps continuously.
        """
        # Freeze EKF updates when tracking is inactive
        if not self.is_tracking:
            self.last_imu_time = None
            return
        if (not event.metadata.get('clock_synchronized', True)
                or event.metadata.get('clock_epoch', getattr(self.synchronizer, 'epoch', None))
                   != getattr(self.synchronizer, 'epoch', None)):
            return
        if (not finite_number(event.timestamp)
                or event.timestamp < max(self._tracking_started_at, self._estimation_started_at)
                or (self.last_imu_time is not None and event.timestamp <= self.last_imu_time)):
            return
        if self.last_imu_time is not None:
            raw_dt = event.timestamp - self.last_imu_time
            dt = raw_dt

            roll, pitch, yaw, rollspeed, pitchspeed, yawspeed = event.data


            gap = dt > .1
            if gap:
                # Use event.timestamp (not time.monotonic()) so subsequent IMU
                # samples with capture timestamps >= event.timestamp are kept.
                await self.on_time_sync_reset(Event(event.timestamp, 'Gap in IMU history'))
                self.kf_yaw.set_time(event.timestamp)
                self.kf_pitch.set_time(event.timestamp)
            else:
                self.kf_yaw.predict(dt, event.timestamp, omega=yawspeed)
                self.kf_pitch.predict(dt, event.timestamp, omega=pitchspeed)
            if self.flight_log is not None and self.flight_log.enabled:
                self.flight_log.record("estimation_imu", imu_timestamp=event.timestamp,
                    raw_dt=raw_dt, dt=dt, attitude_and_rates=event.data,
                    yaw_filter=self.kf_yaw.get_state(), pitch_filter=self.kf_pitch.get_state(),
                    timing=event.metadata)

            
        else:
            gap = False
            self.kf_yaw.set_time(event.timestamp)
            self.kf_pitch.set_time(event.timestamp)
        self.last_imu_time = event.timestamp
        if hasattr(self, '_imu_updated'):
            self._imu_updated.set()
        if gap:
            await self.bus.publish('tracking_anomaly', Event(time.monotonic(), 'Gap in IMU history'))

    def _reset_estimation(self, timestamp, reason):
        """Discard one attempt's estimates without clearing live FCU telemetry."""
        self._estimation_generation += 1
        self._estimation_started_at = max(timestamp, self._estimation_started_at)
        self.kf_yaw.reset()
        self.kf_pitch.reset()
        self.pixel_ekf = PixelScaleEKF(process_noise=20.)
        self.last_imu_time = self.last_vision_time = None
        self.last_valid_vision_time = 0.
        self.target_ever_acquired = False
        self.siam_state = None
        self.smoothed_scale = 1.
        self.scale_rate = self.Vc = 0.
        self.lambda_dot_yaw_inertial = self.lambda_dot_pitch_inertial = 0.
        self.interpolated2draw = self.undistorted_box_offsets = None
        if hasattr(self, '_imu_updated'):
            self._imu_updated.set()
        if self.flight_log is not None and self.flight_log.enabled:
            self.flight_log.record('estimation_reset', reason=reason,
                estimation_generation=self._estimation_generation, reset_timestamp=timestamp)

    async def on_time_sync_reset(self, event):
        await self.on_estimation_reset(event)

    async def on_estimation_reset(self, event):
        if event.timestamp < max(self._last_tracking_event, self._estimation_started_at):
            return
        self._reset_estimation(event.timestamp, event.data)

    async def _wait_for_history(self, timestamp, session, epoch, generation):
        loop = asyncio.get_running_loop()
        deadline = loop.time()+.030
        while not (self.kf_yaw.covers(timestamp) and self.kf_pitch.covers(timestamp)):
            if (not self.is_tracking or session != self._last_tracking_event
                    or generation != self._estimation_generation
                    or epoch != getattr(self.synchronizer, 'epoch', None)):
                return False
            if self.kf_yaw.history and timestamp < self.kf_yaw.history[0]['t']:
                return False
            remaining = deadline-loop.time()
            if remaining <= 0:
                return False
            self._imu_updated.clear()
            try:
                await asyncio.wait_for(self._imu_updated.wait(), remaining)
            except asyncio.TimeoutError:
                return False
        return True

    async def on_tracking_start(self, event: Event):
        if event.timestamp <= self._last_tracking_event:
            return
        self._last_tracking_event = event.timestamp
        self._tracking_started_at = event.timestamp
        print("[Control] Tracking started. Initializing estimators and state variables...")
        try:
            # Telemetry history is shared with the tracker and controller;
            # reset only this estimator's filters, not the telemetry source.
            self.is_tracking = True
            print("[Control] Tracking flag active. Estimators ready.")
            self._reset_estimation(event.timestamp, 'Tracking started')
        except Exception as e:
            print(f"[Control] Error during on_tracking_start init: {e}")
    
    async def on_tracking_stop(self, event: Event):
        if event.timestamp < self._last_tracking_event:
            return
        self._last_tracking_event = event.timestamp
        print("[Control] Tracking stopped. Clearing/Deinitializing tracking states...")
        try:
            self.is_tracking = False
        
            self._reset_estimation(event.timestamp, 'Tracking stopped')
            
        except Exception as e:
            print(f"[Control] Error during on_tracking_stop cleanup: {e}")

    async def on_vision_payload(self, event: Track2ControlPayload):
        if not hasattr(self, '_vision_lock'):
            self._vision_lock = asyncio.Lock()
        async with self._vision_lock:
            await self._process_vision_payload(event)

    async def _process_vision_payload(self, event: Track2ControlPayload):
        """
        Fired by the event bus when Track2ControlPayload arrives.
        Returns the estimation results to be routed to your Guidance Law.
        """
        health = event.state.get('tracking_health') if isinstance(event.state, dict) else None
        if not self.is_tracking:
            return
        if (health is not None and not health.get('measurement_valid', False)):
            # Rejected boxes and recovery scans must still stream live video so the
            # operator/preview never freezes (FPS=0), while never feeding EKF/Vc.
            self._render_and_stream(event, roll=0.0, system_state=self.current_system_state)
            return
        if (not valid_tracking_state(event.state)
                or not finite_number(event.timestamp)
                or event.timestamp < max(self._tracking_started_at, self._estimation_started_at)
                or not 0 <= time.monotonic() - event.timestamp <= VISION_TIMEOUT
                or (self.last_vision_time is not None and event.timestamp <= self.last_vision_time)):
            self._render_and_stream(event, roll=0.0, system_state=self.current_system_state)
            return
        # Only validated, fresh observations count as successful tracking.
        estimation_started = time.monotonic()
        session_event = self._last_tracking_event
        generation = self._estimation_generation
        epoch = getattr(self.synchronizer, 'epoch', None)
        if (not event.metadata.get('timestamp_valid', True)
                or event.metadata.get('clock_epoch', epoch) != epoch
                or not await self._wait_for_history(event.timestamp, session_event, epoch, generation)):
            self._render_and_stream(event, roll=0.0, system_state=self.current_system_state)
            if (not self.is_tracking or session_event != self._last_tracking_event
                    or generation != self._estimation_generation
                    or epoch != getattr(self.synchronizer, 'epoch', None)):
                return
            if self.flight_log is not None and self.flight_log.enabled:
                self.flight_log.record('estimation_rejected', vis_timestamp=event.timestamp,
                    reason='imu_history_unavailable', timing=event.metadata)
            await self.bus.publish('tracking_anomaly', Event(time.monotonic(), 'Unaligned vision/IMU time'))
            return
        if (not self.is_tracking or session_event != self._last_tracking_event
                or generation != self._estimation_generation
                or epoch != getattr(self.synchronizer, 'epoch', None)):
            self._render_and_stream(event, roll=0.0, system_state=self.current_system_state)
            return
        raw_center = tuple(event.state['target_pos'])
        raw_size = tuple(event.state['target_sz'])
        center_visible = (0 <= raw_center[0] <= self.cam_width-1
                          and 0 <= raw_center[1] <= self.cam_height-1)
        scale_valid = (self.camera_model.raw_box_visible(raw_center, raw_size)
                       and (health is None or health.get('scale_valid', False)))
        if not center_visible:
            self.pixel_ekf = PixelScaleEKF(process_noise=20.0)
            self.last_vision_time = event.timestamp
            self.undistorted_box_offsets = None
            if self.flight_log is not None and self.flight_log.enabled:
                self.flight_log.record('estimation_rejected', vis_timestamp=event.timestamp,
                    reason='raw_center_outside', tracker_output_center=raw_center, target_size=raw_size)
            self._render_and_stream(event, roll=0.0)
            return

        self.siam_state = event.state


        interpolated = self.synchronizer.get_interpolated_at_time(event.timestamp)
        if interpolated:
            current_drone_yaw = interpolated[2] if interpolated else 0.0
        else:
            self._render_and_stream(event, roll=0.0, system_state=self.current_system_state)
            return

        self.interpolated2draw = interpolated
        vis_cx = self.siam_state['target_pos'][0]
        vis_cy = self.siam_state['target_pos'][1]
        vis_cw, vis_ch = self.siam_state['target_sz']
        raw_center = (float(vis_cx), float(vis_cy))

        current_drone_roll = interpolated[0] if interpolated else 0.0
        current_drone_pitch = interpolated[1] if interpolated else 0.0

        try:
            if scale_valid:
                ideal_center, ideal_contour, undistorted_area = self.camera_model.measure_box(
                    raw_center, (vis_cw, vis_ch))
                self.undistorted_box_offsets = ideal_contour - ideal_center
            else:
                # A partial box still supplies an angle. Never use its truncated
                # dimensions to infer closing speed, or extrapolate its corners.
                ideal_center = self.camera_model.undistort_pixels([raw_center])[0]
                if not np.all(np.isfinite(ideal_center)):
                    raise ValueError('Nonfinite undistorted center')
                undistorted_area = None
        except ValueError:
            self.pixel_ekf = PixelScaleEKF(process_noise=20.0)
            self.last_vision_time = event.timestamp
            self.undistorted_box_offsets = None
            if self.flight_log is not None and self.flight_log.enabled:
                self.flight_log.record('estimation_rejected', vis_timestamp=event.timestamp,
                                      reason='invalid_undistorted_box')
            self._render_and_stream(event, roll=current_drone_roll)
            return
        vis_cx, vis_cy = map(float, ideal_center)
        self.target_ever_acquired = True
        self.last_valid_vision_time = event.timestamp

        lambda_yaw_rel, lambda_pitch_rel = roll_leveled_angles(
            vis_cx, vis_cy, self.cam_fx, self.cam_fy,
            self.cam_cx, self.cam_cy, current_drone_roll)

        nis_yaw = self.kf_yaw.delayed_update(lambda_yaw_rel, event.timestamp)
        nis_pitch = self.kf_pitch.delayed_update(lambda_pitch_rel, event.timestamp)

        if nis_yaw is not None and nis_pitch is not None:
            nis_residual = nis_yaw + nis_pitch
            
            # For 2D tracking degrees of freedom:
            # > 5.99  -> 95% confidence threshold (Highly recommended for tracking)
            # > 9.21  -> 99% confidence threshold (More loose/forgiving)
            nis_threshold = 13.82  # Adjust as desired
            
            if nis_residual > nis_threshold:
                print(f"[Control] Kinematic breakdown! Statistical NIS: {nis_residual:.2f} (Threshold: {nis_threshold}). Resetting lock.")
                self._render_and_stream(event, roll=current_drone_roll, system_state=self.current_system_state)
                # Recovery subscribers run concurrently. Never publish this
                # rejected observation while their reset is still pending.
                await self.bus.publish("tracking_anomaly", Event(time.monotonic(), f"High EKF NIS Residual: {nis_residual:.2f}"))
                return

        _, self.lambda_dot_yaw_inertial = self.kf_yaw.get_state()
        _, self.lambda_dot_pitch_inertial = self.kf_pitch.get_state()
        
        dt_vision = 0.033 if self.last_vision_time is None else event.timestamp - self.last_vision_time
        dt_vision = max(dt_vision, 0.001)
        self.last_vision_time = event.timestamp

        if health is not None and health.get('size_reacquired'):
            # A validated new baseline is not an observed growth step. Reset
            # even if preceding center-only frames never reached this handler.
            self.pixel_ekf = PixelScaleEKF(process_noise=20.0)
            self.scale_rate = self.Vc = 0.0
        eff_size = math.sqrt(undistorted_area) if scale_valid else None
        
        if not scale_valid:
            self.pixel_ekf = PixelScaleEKF(process_noise=20.0)
            self.scale_rate = 0.0
            # Hold smoothed nominal closing speed; partial boxes never boost Vc.
            self.Vc = max(4.0, min(12.0, self.Vc if self.Vc > 0.1 else 5.0))
        elif not self.pixel_ekf.initialized:
            self.pixel_ekf.x[0, 0] = eff_size
            self.pixel_ekf.initialized = True
            self.smoothed_scale = eff_size
            self.scale_rate = 0.0
            self.Vc = 5.0
        else:
            self.pixel_ekf.predict(dt_vision)
            self.pixel_ekf.update(eff_size)
            self.smoothed_scale, self.scale_rate = self.pixel_ekf.get_state()
            
            norm_growth = self.scale_rate / max(1.0, self.smoothed_scale)
            raw_vc = max(3.0, min(16.0, 5.0 + max(0.0, norm_growth * 60.0)))
            self.Vc = raw_vc if self.Vc < 0.1 else (0.8 * self.Vc + 0.2 * raw_vc)
            
            if math.isnan(self.Vc) or self.Vc < 0.1: 
                self.Vc = 5.0
            if math.isnan(self.lambda_dot_yaw_inertial): 
                self.lambda_dot_yaw_inertial = 0.0
            if math.isnan(self.lambda_dot_pitch_inertial): 
                self.lambda_dot_pitch_inertial = 0.0
                
        # Publish estimation_data to Guidance/Controller FIRST so overlay rendering
        # and streaming never add latency to the flight control command path.
        estimation_payload = {
            "vis_timestamp": event.timestamp,
            "lambda_dot_yaw": self.lambda_dot_yaw_inertial,
            "lambda_dot_pitch": self.lambda_dot_pitch_inertial,
            "Vc_estimate": self.Vc,
            "smoothed_scale": self.smoothed_scale,
            "scale_rate": self.scale_rate,
            "scale_valid": scale_valid,
            "vis_cx": vis_cx,
            "vis_cy": vis_cy,
            "target_height": float(vis_ch),
            "measured_pitch_rel": float(lambda_pitch_rel),
            "drone_yaw": current_drone_yaw,
            "drone_pitch": current_drone_pitch,
            "drone_roll": current_drone_roll,
            "current_alt": self.current_alt,
            "cam_fx": self.cam_fx,     # <— add
            "cam_fy": self.cam_fy,     # <— add
            "cam_cx": self.cam_cx,     # <— add
            "cam_cy": self.cam_cy,     # <— add
            "timing": dict(event.metadata, estimation_started_monotonic=estimation_started,
                           estimation_generation=generation,
                           estimation_finished_monotonic=time.monotonic()),
        }

        await self.bus.publish("estimation_data", Event(time.monotonic(), estimation_payload))

        if self.flight_log is not None and self.flight_log.enabled:
            self.flight_log.record("estimation", **estimation_payload,
                frame_age_s=time.monotonic() - event.timestamp,
                tracker_output_center=raw_center, target_size=(vis_cw, vis_ch),
                raw_box_scale=math.sqrt(vis_cw*vis_ch),
                undistorted_box_area=undistorted_area, undistorted_box_scale=eff_size,
                egomotion_offset=self.siam_state.get('egomotion_offset'),
                camera_width=self.cam_width, camera_height=self.cam_height,
                distortion_coefficients=self.dist_coeffs,
                neural_center=self.siam_state.get('neural_target_pos'),
                neural_size=self.siam_state.get('neural_target_sz'),
                kalman_tracks=[dict(id=track.id, coasts=track.n_coasts,
                                    box=track.k_coords_float())
                               for track in self.siam_state.get('kalman_boxes', [])],
                confidence=self.siam_state['cls_score'],
                synchronized_attitude_and_rates=interpolated,
                measured_yaw_rel=lambda_yaw_rel,
                nis_yaw=nis_yaw, nis_pitch=nis_pitch,
                yaw_filter=self.kf_yaw.get_state(), pitch_filter=self.kf_pitch.get_state(),
                dt_vision=dt_vision)

        empty_json = {
                "label": " ",
                "x": float(0),
                "y": float(0),
                "w": float(0),
                "h": float(0)}
        result_json = json.dumps(empty_json)
        send_json_to_server(result_json, self.nsu_ip, self.nsu_nn_port)

        self._render_and_stream_ekf(event, roll=current_drone_roll, system_state=self.current_system_state)

    def _handle_target_lost(self, ts):
        """Helper to maintain scale velocities if briefly occluded."""
        self.Vc = 4.0
        smoothed_scale, scale_rate = 1.0, 0.0
        lambda_dot_yaw, lambda_dot_pitch = 0.0, 0.0
        
        if self.target_ever_acquired:
            if ts - self.last_valid_vision_time > 2.0:
                self.target_ever_acquired = False
            else:
                # Coast on previous estimates
                _, lambda_dot_yaw = self.kf_yaw.get_state()
                _, lambda_dot_pitch = self.kf_pitch.get_state()
                smoothed_scale, scale_rate = self.pixel_ekf.get_state()
                norm_growth = scale_rate / max(1.0, smoothed_scale)
                Vc = max(2.0, min(25.0, 4.0 + max(0.0, norm_growth * 150.0)))
                
        return {
             "timestamp": ts,
             "lambda_dot_yaw": lambda_dot_yaw,
             "lambda_dot_pitch": lambda_dot_pitch,
             "Vc_estimate": self.Vc,
             "smoothed_scale": smoothed_scale,
             "scale_rate": scale_rate,
             "cx": self.cam_cx,
             "cy": self.cam_cy,
             "drone_yaw": 0.0
        }

    def _update_pixel_scale(self, eff_size, dt_vision):
        """Helper for bounding box scale EKF logic."""
        if not self.pixel_ekf.initialized:
            self.pixel_ekf.x[0, 0] = eff_size
            self.pixel_ekf.initialized = True
            return 0.0, eff_size, 0.0
            
        self.pixel_ekf.predict(dt_vision)
        self.pixel_ekf.update(eff_size)
        smoothed_scale, scale_rate = self.pixel_ekf.get_state()
        
        norm_growth = scale_rate / max(1.0, smoothed_scale)
        Vc = max(2.0, min(25.0, 4.0 + max(0.0, norm_growth * 150.0)))
        
        return Vc, smoothed_scale, scale_rate

    def _render_and_stream(self, event, roll, system_state=None):
        self.renderer.render(event, roll, system_state, estimator=self)

    def _render_and_stream_ekf(self, event, roll, system_state=None):
        self.renderer.render_ekf(event, roll, system_state, estimator=self)

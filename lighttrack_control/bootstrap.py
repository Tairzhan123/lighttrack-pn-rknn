"""Composition root: hardware construction and event wiring live here."""

import asyncio
from contextlib import AsyncExitStack
from dataclasses import dataclass
import math
import time
import logging

from lighttrack_control.application.roi import RoiHandler
from lighttrack_control.application.zoom import build_zoom_handler
from lighttrack_control.domain.events import Event
from lighttrack_control.infrastructure.camera import CameraSource
from lighttrack_control.infrastructure.event_bus import EventBus

logger = logging.getLogger(__name__)


@dataclass
class Components:
    states: object
    stream: object
    tracker: object
    detector: object
    estimator: object
    guidance: object
    controller: object
    mavlink: object
    roi: object
    ptz: object = None
    image_ops: object = None
    preview: object = None


def register_subscriptions(bus, parts, flight_log=None):
    """The complete active event graph, registered exactly once."""
    subscriptions = {
        "frame_received": [parts.states.on_frame_received, parts.stream.on_frame_received,
                           parts.detector.on_frame_received],
        "frame_2_track": [parts.tracker.track],
        "frame_tracked": [parts.states.on_frame_tracked, parts.estimator.on_vision_payload],
        "tracking_start": [parts.states.on_tracking_start, parts.tracker.on_tracking_start,
                           parts.stream.on_tracking_start, parts.estimator.on_tracking_start,
                           parts.detector.on_tracking_start, parts.controller.on_tracking_start],
        "tracking_stop": [parts.states.on_tracking_stop, parts.tracker.on_tracking_stop,
                          parts.stream.on_tracking_stop, parts.estimator.on_tracking_stop,
                          parts.detector.on_tracking_stop, parts.controller.on_tracking_stop],
        "force_update_anchor": [parts.tracker.on_force_update_anchor],
        "tracker_initialized": [parts.states.on_tracker_initialized],
        "nn_initialized": [parts.states.on_nn_initialized],
        "mavlink_initialized": [parts.states.on_mavlink_initialized],
        "controller_initialized": [parts.states.on_controller_initialized],
        "tracking_anomaly": [parts.states.on_tracking_anomaly],
        "phase_latched": [parts.states.on_terminal_phase_latched],
        "state_changed": [parts.mavlink.on_state_changed, parts.estimator.on_state_changed,
                          parts.controller.on_state_changed, parts.guidance.on_state_changed],
        "imu_data": [parts.estimator.on_imu_data],
        "time_sync_reset": [parts.states.on_tracking_anomaly, parts.estimator.on_time_sync_reset],
        "ekf_force_reset": [parts.estimator.on_estimation_reset],
        "current_alt": [parts.estimator.on_current_alt],
        "current_mode_id": [parts.states.on_current_mode_id_received,
                            parts.controller.on_current_mode_id_received],
        "script_requested_mode_20": [parts.states.on_script_requested_mode_20],
        "estimation_data": [parts.guidance.compute_acceleration],
        "guidance_data": [parts.controller.run_controller],
        "roi_update": [parts.roi.on_update],
    }
    if parts.ptz is not None:
        subscriptions['zoom_request'] = [parts.ptz.on_zoom_request]
    for name, callbacks in subscriptions.items():
        for callback in callbacks:
            bus.subscribe(name, callback)
    if flight_log is not None:
        bus.subscribe("tracking_start", flight_log.on_tracking_start)
        bus.subscribe("tracking_stop", flight_log.on_tracking_stop)
        bus.subscribe("state_changed", flight_log.on_state_changed)


def build_components(config, bus, resources):
    # Resolve hardware imports before opening resources. CLI and pure modules
    # remain usable on machines without RKNN, GStreamer or MAVLink.
    from lighttrack_control.algorithms.synchronization import AttitudeSynchronizer
    from lighttrack_control.algorithms.camera import CameraModel
    from lighttrack_control.infrastructure.calibration import load_calibration
    from lighttrack_control.application.controller import DroneController
    from lighttrack_control.application.detection import NnDetectorManager
    from lighttrack_control.application.estimation import EventDrivenEstimator
    from lighttrack_control.application.guidance import CoordinatedNavigationHandler
    from lighttrack_control.application.state_manager import StatesHandler
    from lighttrack_control.application.stream_manager import StreamManager
    from lighttrack_control.application.tracking import TrackingManager
    from lighttrack_control.infrastructure.mavlink import MavlinkAttitudeReader
    from lighttrack_control.infrastructure.mjpeg_preview import MjpegPreviewServer
    from lighttrack_control.infrastructure.streaming import GstStreamer
    from lighttrack_control.infrastructure.image_ops import ImageOperations

    network = config.network
    image_ops = ImageOperations(config.image_processing)
    camera_model = CameraModel.from_calibration(
        load_calibration(config.models.calibration),
        config.video.width,
        config.video.height,
    )
    preview = None
    if config.preview.enabled:
        loop = asyncio.get_running_loop()
        vid_w = int(config.video.width)
        vid_h = int(config.video.height)

        def _on_preview_roi(data):
            nx = float(data["nx"])
            ny = float(data["ny"])
            nw = float(data["nw"])
            nh = float(data["nh"])
            if not all(math.isfinite(v) for v in (nx, ny, nw, nh)):
                raise ValueError("ROI coordinates must be finite")
            payload = {
                "squareX": int(round(nx * vid_w)),
                "squareY": int(round(ny * vid_h)),
                "squareWidth": max(12, int(round(nw * vid_w))),
                "squareHeight": max(12, int(round(nh * vid_h))),
                "windowWidth": vid_w,
                "windowHeight": vid_h,
            }
            asyncio.run_coroutine_threadsafe(
                bus.publish("roi_update", Event(time.monotonic(), payload)),
                loop,
            )

        def _on_preview_stop():
            asyncio.run_coroutine_threadsafe(
                bus.publish("tracking_stop", Event(time.monotonic(), None)),
                loop,
            )

        preview = MjpegPreviewServer(
            host=config.preview.host,
            port=config.preview.port,
            jpeg_quality=config.preview.jpeg_quality,
            on_roi=_on_preview_roi,
            on_stop=_on_preview_stop,
        ).start()
        resources.callback(preview.close)
    streamer = GstStreamer(
        config.video.width,
        config.video.height,
        config.camera.fps,
        network.remote_host,
        network.video_port,
        tracker_guard_enabled=config.tracker_guard.enabled,
        image_ops=image_ops,
        recording=config.recording,
        preview_server=preview,
    )
    resources.callback(streamer.close)
    synchronizer = AttitudeSynchronizer(max_history=config.attitude_history_size)
    mavlink = MavlinkAttitudeReader(bus, synchronizer, config.mavlink.device, config.mavlink.baud,
                                  static_debug=config.static_debug)
    resources.callback(mavlink.close)
    tracker = TrackingManager(
        bus,
        config.models.tracker_template,
        config.models.tracker_search,
        streamer,
        synchronizer,
        width=config.video.width,
        height=config.video.height,
        camera_model=camera_model,
        tracker_guard_config=config.tracker_guard,
        image_ops=image_ops,
        hardware_config=config.hardware,
        tracker_policy_config=config.tracker_policy,
    )
    resources.callback(tracker.close)
    detector = NnDetectorManager(
        bus,
        config.models.detector,
        network.remote_host,
        network.detection_port,
        image_ops=image_ops,
        width=config.video.width,
        height=config.video.height,
        tpes=config.hardware.detector_tpes,
        core_masks=config.hardware.resolved_detector_masks(),
    )
    resources.callback(detector.close)
    estimator = EventDrivenEstimator(
        synchronizer, streamer, mavlink, network.remote_host, network.detection_port, bus,
        calibration_path=config.models.calibration,
        width=config.video.width, height=config.video.height,
        static_debug=config.static_debug,
        camera_model=camera_model,
        image_ops=image_ops,
    )
    return Components(
        states=StatesHandler(bus, stable_frame_threshold=config.stable_frame_threshold),
        stream=StreamManager(streamer, bus), tracker=tracker, detector=detector,
        estimator=estimator, guidance=CoordinatedNavigationHandler(bus, pn_config=config.pn_guidance),
        controller=DroneController(mavlink, bus, static_debug=config.static_debug, controller_config=config.controller), mavlink=mavlink,
        roi=RoiHandler(bus, config.video.width, config.video.height),
        ptz=build_zoom_handler(config.ptz, resources),
        image_ops=image_ops,
        preview=preview,
    )


async def run_application(config):
    from lighttrack_control.infrastructure.calibration import load_calibration
    from lighttrack_control.infrastructure.udp import JsonUDPListener, send_json_to_server
    from lighttrack_control.infrastructure.flight_log import FlightLog

    config.validate()
    missing = config.missing_assets()
    if missing:
        raise ValueError("Required assets are missing:\n" + "\n".join(missing))
    load_calibration(config.models.calibration)
    bus = EventBus()
    tasks = []
    parts = None
    shutdown_error = None
    async with AsyncExitStack() as resources:
        try:
            flight_log = FlightLog(config.logging, static_debug=config.static_debug)
            resources.callback(flight_log.close)
            await flight_log.start()
            parts = build_components(config, bus, resources)
            for part in (parts.mavlink, parts.tracker, parts.estimator, parts.guidance, parts.controller):
                part.flight_log = flight_log
            register_subscriptions(bus, parts, flight_log)
            camera = CameraSource(config.camera, config.video,image_ops=parts.image_ops)
            resources.callback(camera.close)
            camera.open()
            transport, _ = await asyncio.get_running_loop().create_datagram_endpoint(
                lambda: JsonUDPListener(bus),
                local_addr=(config.network.listen_host, config.network.listen_port),
            )
            resources.callback(transport.close)
            await bus.publish("tracker_initialized", Event(time.monotonic(), True))
            await bus.publish("controller_initialized", Event(time.monotonic(), True))

            def heartbeat():
                send_json_to_server(config.network.heartbeat_message,
                                    config.network.remote_host, config.network.detection_port)

            for name, coroutine in (
                ("mavlink", parts.mavlink.run()),
                ("detector", parts.detector.run_worker()),
                ("control_watchdog", parts.controller.run_watchdog()),
                ("camera", camera.run(bus, before_frame=heartbeat)),
            ):
                tasks.append(asyncio.create_task(coroutine, name=name))
            if parts.ptz is not None:
                tasks.append(asyncio.create_task(parts.ptz.run(), name='ptz_zoom'))
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        finally:
            # Stop data producers first; keep telemetry alive until control
            # shutdown has received its mode and parameter confirmations.
            for task in tasks:
                if task.get_name() != "mavlink":
                    task.cancel()
            await bus.close()
            if parts is not None:
                try:
                    await asyncio.wait_for(parts.controller.shutdown(), timeout=7.0)
                except Exception as exc:
                    shutdown_error = exc
                    logger.exception("Control shutdown was not confirmed before closing MAVLink")
            for task in tasks:
                # The zoom worker was cancelled above and is finishing its
                # final serial stop; do not interrupt it with a second cancel.
                if task.get_name() != 'ptz_zoom':
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
    if shutdown_error is not None:
        raise shutdown_error

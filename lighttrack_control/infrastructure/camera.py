"""Owns camera acquisition (V4L2+RGA or hardened GStreamer fallback, zero OpenCV)."""

import asyncio
import logging
from pathlib import Path
import queue
import threading
import time

from lighttrack_control.domain.events import Event

logger = logging.getLogger(__name__)


class _GStreamerCapture:
    """Zero-OpenCV GStreamer V4L2 or local-file capture using rknn-camera-preview safeguards."""

    def __init__(self, camera_config, video_config):
        import gi

        gi.require_version("Gst", "1.0")
        gi.require_version("GstVideo", "1.0")
        from gi.repository import Gst, GstVideo

        Gst.init(None)
        self._gst = Gst
        self._gst_video = GstVideo
        self._timeout_ns = max(1, int(camera_config.read_timeout_ms)) * 1_000_000
        self._segment = None

        device = camera_config.device
        if isinstance(device, str) and device.startswith("udp://"):
            from urllib.parse import parse_qs, urlparse

            parsed = urlparse(device)
            port = parsed.port
            if port is None:
                raise ValueError(f"UDP camera URI must include a port: {device}")
            codec = parse_qs(parsed.query).get("codec", ["h264"])[0].lower()
            if codec == "h265":
                rtp_chain = (
                    "application/x-rtp,media=video,encoding-name=H265 "
                    "! rtph265depay ! h265parse ! mppvideodec"
                )
            else:
                rtp_chain = (
                    "application/x-rtp,media=video,encoding-name=H264 "
                    "! rtph264depay ! h264parse ! mppvideodec"
                )
            description = (
                f"udpsrc name=input ! {rtp_chain} "
                "! videoscale ! videoconvert "
                f"! video/x-raw,format=BGR,width={video_config.width},height={video_config.height} "
                "! appsink name=frames sync=false max-buffers=1 drop=true"
            )
            self.pipeline = Gst.parse_launch(description)
            udpsrc = self.pipeline.get_by_name("input")
            udpsrc.set_property("port", int(port))
            if parsed.hostname and parsed.hostname != "0.0.0.0":
                udpsrc.set_property("address", parsed.hostname)
        elif isinstance(device, str) and not device.startswith("/dev/video"):
            uri = Path(device).resolve().as_uri()
            description = (
                "uridecodebin name=input input. ! video/x-raw ! queue "
                "! videoscale ! videoconvert "
                f"! video/x-raw,format=BGR,width={video_config.width},height={video_config.height} "
                "! appsink name=frames sync=false max-buffers=2 drop=false"
            )
            self.pipeline = Gst.parse_launch(description)
            self.pipeline.get_by_name("input").set_property("uri", uri)
        else:
            dev_path = f"/dev/video{device}" if isinstance(device, int) else str(device)
            description = (
                "v4l2src name=input do-timestamp=true "
                f"! video/x-raw,format={camera_config.pixel_format},"
                f"width={camera_config.width},height={camera_config.height} "
                "! videoscale ! videoconvert "
                f"! video/x-raw,format=BGR,width={video_config.width},height={video_config.height} "
                "! appsink name=frames sync=false max-buffers=1 drop=true"
            )
            self.pipeline = Gst.parse_launch(description)
            self.pipeline.get_by_name("input").set_property("device", dev_path)

        self.sink = self.pipeline.get_by_name("frames")
        if self.pipeline.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
            bus_msg = self.pipeline.get_bus().pop_filtered(Gst.MessageType.ERROR)
            self.pipeline.set_state(Gst.State.NULL)
            if bus_msg is not None:
                error, _ = bus_msg.parse_error()
                raise OSError(error.message)
            raise OSError(f"Cannot start GStreamer capture for {device}")

    def read(self):
        import numpy as np

        Gst = self._gst
        GstVideo = self._gst_video
        sample = self.sink.emit("try-pull-sample", self._timeout_ns)
        read_now = time.monotonic()
        if sample is None:
            bus_msg = self.pipeline.get_bus().pop_filtered(Gst.MessageType.ERROR)
            if bus_msg is not None:
                error, _ = bus_msg.parse_error()
                raise OSError(error.message)
            if self.sink.get_property("eos"):
                return None, {}
            raise TimeoutError("GStreamer video source stopped delivering frames")

        info = GstVideo.VideoInfo.new_from_caps(sample.get_caps())
        if info is None:
            raise OSError("Could not parse GStreamer video caps")
        buf = sample.get_buffer()
        meta = GstVideo.buffer_get_video_meta(buf)
        stride = meta.stride[0] if meta is not None else info.stride[0]
        offset = meta.offset[0] if meta is not None else info.offset[0]
        mapped, mapping = buf.map(Gst.MapFlags.READ)
        if not mapped:
            raise OSError("Could not map GStreamer BGR video frame")
        try:
            frame = np.ndarray(
                (info.height, info.width, 3),
                dtype=np.uint8,
                buffer=mapping.data,
                offset=offset,
                strides=(stride, 3, 1),
            ).copy()
        finally:
            buf.unmap(mapping)

        driver_timestamp = None
        if buf.pts != Gst.CLOCK_TIME_NONE:
            clock = self.pipeline.get_clock()
            if self._segment is None:
                event = self.sink.get_static_pad("sink").get_sticky_event(Gst.EventType.SEGMENT, 0)
                if event is not None:
                    self._segment = event.parse_segment()
            if clock is not None and self._segment is not None:
                running_pts = self._segment.to_running_time(Gst.Format.TIME, buf.pts)
                if running_pts != Gst.CLOCK_TIME_NONE:
                    age_ns = clock.get_time() - self.pipeline.get_base_time() - running_pts
                    if 0 <= age_ns <= 1_500_000_000:
                        driver_timestamp = read_now - age_ns / 1e9

        extra = {
            "capture_backend": "gstreamer",
            "driver_timestamp": driver_timestamp,
            "driver_timestamp_monotonic": driver_timestamp is not None,
            "frame_processing_finished_monotonic": time.monotonic(),
        }
        return frame, extra

    def release(self):
        if self.pipeline is not None:
            self.pipeline.set_state(self._gst.State.NULL)
            self.pipeline = None


class CameraSource:
    """Single-owner camera reader with latest-frame Queue(maxsize=1) handoff."""

    def __init__(self, camera_config, video_config, *, image_ops=None):
        self.config = camera_config
        self.video = video_config
        self.capture = None
        self.image_ops = image_ops
        is_v4l2 = isinstance(camera_config.device, int) or (
            isinstance(camera_config.device, str) and camera_config.device.startswith("/dev/video")
        )
        self._rga_capture = image_ops is not None and image_ops.backend == "rga" and is_v4l2
        self._frames = queue.Queue(maxsize=1)
        self._stop = threading.Event()
        self._finished = threading.Event()
        self._loop = None
        self._frame_ready = None
        self._thread = None
        self._error = None
        self._frame_id = 0
        self._last_timestamp = None
        self._last_driver_timestamp = None

    def open(self):
        if self._rga_capture:
            from lighttrack_control.infrastructure.rga import RgaCapture

            self.capture = RgaCapture(self.config, self.video, self.image_ops.engine)
            logger.info(
                "Camera backend: V4L2 + RGA; %dx%d %s -> %dx%d BGR; "
                "FPS request accepted=%s reported_fps=%s; driver timestamps, exposure unverified",
                self.config.width,
                self.config.height,
                self.config.pixel_format,
                self.video.width,
                self.video.height,
                self.capture.fps_accepted,
                self.capture.actual_fps,
            )
            return
        self.capture = _GStreamerCapture(self.config, self.video)
        logger.info(
            "Camera backend: GStreamer (no OpenCV); device=%s -> %dx%d BGR; timestamps=%s",
            self.config.device,
            self.video.width,
            self.video.height,
            self.config.timestamp_source,
        )

    def _capture_frames(self, capture):
        try:
            while not self._stop.is_set():
                read_started = time.monotonic()
                frame, extra = capture.read()
                read_time = time.monotonic()
                if frame is None:
                    break
                timestamp = read_time
                driver_timestamp = extra.get("driver_timestamp")
                timestamp_valid = True
                source = "read_completion"
                if self.config.timestamp_source == "hardware_monotonic":
                    timestamp_valid = (
                        driver_timestamp is not None
                        and 0 <= read_time - driver_timestamp <= 0.5
                        and extra.get("driver_timestamp_monotonic", True)
                        and (self._last_driver_timestamp is None or driver_timestamp > self._last_driver_timestamp)
                    )
                    if timestamp_valid:
                        timestamp = driver_timestamp
                        self._last_driver_timestamp = driver_timestamp
                        source = "hardware_monotonic"
                    else:
                        source = "invalid_hardware_timestamp"
                self._last_timestamp = timestamp
                self._frame_id += 1
                metadata = dict(
                    frame_id=self._frame_id,
                    frame_read_started_monotonic=read_started,
                    frame_received_monotonic=read_time,
                    frame_timestamp=timestamp,
                    timestamp_source=source,
                    timestamp_valid=timestamp_valid,
                    driver_timestamp=driver_timestamp,
                    exposure_time_verified=False,
                )
                metadata.update(extra)
                if self.image_ops is not None:
                    metadata["image_operations"] = self.image_ops.diagnostics()
                try:
                    self._frames.put_nowait(Event(timestamp, frame, metadata))
                except queue.Full:
                    try:
                        self._frames.get_nowait()
                    except queue.Empty:
                        pass
                    self._frames.put_nowait(Event(timestamp, frame, metadata))
                if self._loop is not None and self._frame_ready is not None:
                    try:
                        self._loop.call_soon_threadsafe(self._frame_ready.set)
                    except RuntimeError:
                        pass
        except Exception as exc:
            self._error = exc
        finally:
            try:
                capture.release()
            finally:
                self.capture = None
                self._finished.set()
                if self._loop is not None and self._frame_ready is not None:
                    try:
                        self._loop.call_soon_threadsafe(self._frame_ready.set)
                    except RuntimeError:
                        pass

    async def run(self, bus, before_frame=None):
        if self.capture is None:
            raise RuntimeError("Camera has not been opened")
        self._loop = asyncio.get_running_loop()
        self._frame_ready = asyncio.Event()
        self._thread = threading.Thread(
            target=self._capture_frames,
            args=(self.capture,),
            name="camera-capture",
            daemon=True,
        )
        self._thread.start()
        try:
            while True:
                self._frame_ready.clear()
                try:
                    event = self._frames.get_nowait()
                except queue.Empty:
                    if self._finished.is_set():
                        if self._error is not None:
                            raise self._error
                        return
                    try:
                        await asyncio.wait_for(self._frame_ready.wait(), timeout=0.05)
                    except asyncio.TimeoutError:
                        pass
                    continue
                if before_frame is not None:
                    before_frame()
                await bus.publish("frame_received", event)
        finally:
            self._stop.set()

    def close(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=0.5)
            if self._thread.is_alive():
                logger.warning("Camera read is still blocked; device release deferred to capture worker")
            return
        if self.capture is not None:
            self.capture.release()
            self.capture = None

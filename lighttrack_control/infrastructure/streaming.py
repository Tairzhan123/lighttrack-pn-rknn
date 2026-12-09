"""Hardened GStreamer RTP + optional MP4 recorder + optional loopback MJPEG preview (no OpenCV)."""

from contextlib import AbstractContextManager
import logging
from pathlib import Path
import threading
import time

from lighttrack_control.visualization.overlays import draw_tracker_guard_badge

logger = logging.getLogger(__name__)


def _check_gst_error(gst_module, message):
    if message is not None and message.type == gst_module.MessageType.ERROR:
        error, debug = message.parse_error()
        detail = f"{error.message} ({debug})" if debug else error.message
        raise OSError(detail)


def _pad_bgr_rows(frame):
    """Align BGR888 rows to 4-byte boundaries as required by GStreamer video/x-raw."""
    import numpy as np

    arr = np.ascontiguousarray(frame)
    h, w = arr.shape[:2]
    padding = -(3 * w) % 4
    if not padding:
        return arr.tobytes()
    rows = arr.reshape(h, w * 3)
    return np.pad(rows, ((0, 0), (0, padding))).tobytes()


class GstStreamer(AbstractContextManager):
    """Low-latency GStreamer H.265 RTP streamer with optional MP4 recording & MJPEG preview.

    Incorporates rknn-camera-preview safeguards:
    - All external properties (host, port, location) are set via ``set_property``,
      never interpolated into ``Gst.parse_launch``.
    - Explicit ``set_state(PLAYING)``, ``push-buffer``, and ``Gst.Bus`` error checks.
    - Monotonic relative PTS and 4-byte row-stride alignment.
    - Clean EOS finalization for MP4 recording and automatic partial-file cleanup.
    """

    def __init__(
        self,
        width,
        height,
        fps,
        nsu_ip=None,
        stream_port=None,
        *,
        tracker_guard_enabled=False,
        image_ops=None,
        recording=None,
        preview_server=None,
    ):
        self.stream_w = int(width)
        self.stream_h = int(height)
        self.fps = int(fps)
        self.tracker_guard_enabled = bool(tracker_guard_enabled)
        self.image_ops = image_ops
        self.preview_server = preview_server
        self._rga_stream = image_ops is not None and image_ops.backend == "rga"
        self._max_buffer_bytes = (
            self.stream_w * self.stream_h * 3 // 2 if self._rga_stream else self.stream_w * self.stream_h * 3
        )
        self._recording_path = None
        self._recording_enabled = bool(recording is not None and recording.enabled)
        self._udp_enabled = bool(nsu_ip) and bool(stream_port)
        self.pipeline = None
        self.appsrc = None
        self._gst = None
        self._closed = False
        self.frames_count = 0
        self._first_pts_ns = None
        self._last_pts_ns = -1
        self._loop_time = time.monotonic()
        # Use a non-blocking latest-frame worker thread for live UDP streaming so
        # RGA NV12 conversion + GStreamer push never stalls the asyncio control loop.
        self._async_push = self._udp_enabled
        self._worker_stop = threading.Event()
        self._worker_cond = threading.Condition()
        self._pending_item = None
        self._worker_thread = None

        if self._recording_enabled:
            self._recording_path = Path(recording.path)
            if self._recording_path.exists() and not recording.overwrite:
                raise ValueError(f"Recording output already exists: {self._recording_path}")
            self._recording_path.parent.mkdir(parents=True, exist_ok=True)

        if self._udp_enabled or self._recording_enabled:
            self._init_gstreamer(nsu_ip, stream_port, recording)

        if self._async_push:
            self._worker_thread = threading.Thread(
                target=self._worker_loop, name="gst-streamer", daemon=True
            )
            self._worker_thread.start()

    def _init_gstreamer(self, nsu_ip, stream_port, recording):
        import gi

        gi.require_version("Gst", "1.0")
        from gi.repository import Gst

        Gst.init(None)
        self._gst = Gst

        # When recording MP4, allow blocking briefly only if UDP is not active;
        # live RTP always stays non-blocking with downstream leaky queues.
        block_flag = "false" if self._udp_enabled else "true"
        parts = [
            f"appsrc name=appsrc is-live={'true' if self._udp_enabled else 'false'} "
            f"format=time block={block_flag} max-bytes={self._max_buffer_bytes} ! tee name=out"
        ]

        if self._udp_enabled:
            conversion = "" if self._rga_stream else "! videoconvert ! video/x-raw,format=I420 "
            parts.append(
                "out. ! queue max-size-buffers=1 max-size-bytes=0 max-size-time=0 leaky=downstream "
                f"{conversion}! mpph265enc gop=5 header-mode=1 "
                "! rtph265pay config-interval=1 pt=96 ! udpsink name=udpout sync=false"
            )

        if self._recording_enabled:
            codec = (recording.codec or "h264").lower()
            if codec == "h265":
                encoder = "mpph265enc"
                parser = "h265parse"
            elif self.stream_w < 96:
                encoder = "x264enc tune=zerolatency speed-preset=ultrafast"
                parser = "h264parse"
            else:
                encoder = "mpph264enc"
                parser = "h264parse"
            rec_conversion = "" if self._rga_stream else "! videoconvert ! video/x-raw,format=NV12 "
            parts.append(
                f"out. ! queue {rec_conversion}! {encoder} ! {parser} "
                "! mp4mux faststart=true ! filesink name=fileout sync=false"
            )

        self.pipeline = Gst.parse_launch(" ".join(parts))
        self.appsrc = self.pipeline.get_by_name("appsrc")
        pixel_format = "NV12" if self._rga_stream else "BGR"
        caps_str = (
            f"video/x-raw,format={pixel_format},width={self.stream_w},"
            f"height={self.stream_h},framerate={self.fps}/1"
        )
        if self._rga_stream:
            caps_str += ",colorimetry=bt601"
        self.appsrc.set_property("caps", Gst.Caps.from_string(caps_str))

        if self._udp_enabled:
            udpsink = self.pipeline.get_by_name("udpout")
            udpsink.set_property("host", str(nsu_ip))
            udpsink.set_property("port", int(stream_port))
        if self._recording_enabled:
            filesink = self.pipeline.get_by_name("fileout")
            filesink.set_property("location", str(self._recording_path))

        if self.pipeline.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
            bus_msg = self.pipeline.get_bus().pop_filtered(Gst.MessageType.ERROR)
            self.pipeline.set_state(Gst.State.NULL)
            _check_gst_error(Gst, bus_msg)
            raise OSError("Could not start the GStreamer output pipeline")

        logger.info(
            "Stream pipeline ready (%dx%d@%d udp=%s mp4=%s rga=%s)",
            self.stream_w,
            self.stream_h,
            self.fps,
            self._udp_enabled,
            self._recording_enabled,
            self._rga_stream,
        )

    def _compute_pts_ns(self, timestamp):
        Gst = self._gst
        default_step = Gst.SECOND // max(1, self.fps)
        if timestamp is not None:
            pts_ns = int(round(float(timestamp) * 1e9))
            if self._first_pts_ns is None:
                self._first_pts_ns = pts_ns
            relative = max(self._last_pts_ns + 1, pts_ns - self._first_pts_ns)
        else:
            relative = 0 if self._last_pts_ns < 0 else self._last_pts_ns + default_step
        self._last_pts_ns = relative
        return relative, default_step

    def _worker_loop(self):
        while not self._worker_stop.is_set():
            with self._worker_cond:
                self._worker_cond.wait_for(
                    lambda: self._pending_item is not None or self._worker_stop.is_set(),
                    timeout=0.25,
                )
                if self._worker_stop.is_set() or self._pending_item is None:
                    continue
                item = self._pending_item
                self._pending_item = None
            try:
                frame, timestamp, state_name, tracking, preview_meta = item
                self._push_frame_sync(
                    frame,
                    timestamp=timestamp,
                    state_name=state_name,
                    tracking=tracking,
                    preview_meta=preview_meta,
                )
            except Exception:
                logger.warning("Async streamer push failed", exc_info=True)

    def push_to_pipeline(self, frame, *, timestamp=None, state_name=None, tracking=False, **preview_meta):
        """Queue or push an outgoing frame to MJPEG preview and GStreamer."""
        if self._closed or frame is None:
            return
        if self._async_push and self._worker_thread is not None:
            with self._worker_cond:
                self._pending_item = (frame, timestamp, state_name, tracking, preview_meta)
                self._worker_cond.notify()
            return
        self._push_frame_sync(
            frame,
            timestamp=timestamp,
            state_name=state_name,
            tracking=tracking,
            preview_meta=preview_meta,
        )

    def _push_frame_sync(self, frame, *, timestamp=None, state_name=None, tracking=False, preview_meta=None):
        """Prepare an outgoing frame, forward to MJPEG preview, and push to GStreamer."""
        if self._closed or frame is None:
            return
        if self.image_ops is not None:
            resized = self.image_ops.resize(frame, (self.stream_w, self.stream_h), copy=False)
        else:
            import numpy as np

            arr = np.asarray(frame)
            if arr.shape[:2] == (self.stream_h, self.stream_w):
                resized = arr
            else:
                from PIL import Image

                resized = np.asarray(
                    Image.fromarray(arr).resize((self.stream_w, self.stream_h), Image.Resampling.BILINEAR)
                ).copy()

        annotated = draw_tracker_guard_badge(resized, self.tracker_guard_enabled)

        if self.preview_server is not None:
            capture_ns = int(round(float(timestamp) * 1e9)) if timestamp is not None else 0
            meta = preview_meta or {}
            self.preview_server.publish(
                annotated,
                is_bgr=True,
                capture_ns=capture_ns,
                state=state_name,
                tracking=tracking,
                score=meta.get("score"),
                track_ms=meta.get("track_ms"),
                peak_separation=meta.get("peak_separation"),
                active_template_index=meta.get("active_template_index"),
                recovery_scan=bool(meta.get("recovery_scan", False)),
            )

        if self.pipeline is None or self.appsrc is None:
            self.frames_count += 1
            return

        Gst = self._gst
        if self._udp_enabled and self.appsrc.get_property("current-level-bytes") >= self._max_buffer_bytes:
            return

        if self._rga_stream:
            payload = self.image_ops.nv12(annotated).tobytes()
        else:
            payload = _pad_bgr_rows(annotated)

        buf = Gst.Buffer.new_allocate(None, len(payload), None)
        buf.fill(0, payload)
        pts_ns, duration_ns = self._compute_pts_ns(timestamp)
        buf.pts = buf.dts = int(pts_ns)
        buf.duration = int(duration_ns)

        flow = self.appsrc.emit("push-buffer", buf)
        if flow != Gst.FlowReturn.OK:
            bus_msg = self.pipeline.get_bus().pop_filtered(Gst.MessageType.ERROR)
            _check_gst_error(Gst, bus_msg)
            raise OSError(f"GStreamer push-buffer failed with status {flow}")

        self.frames_count += 1
        if self.frames_count % 30 == 0:
            now = time.monotonic()
            span = max(1e-6, now - self._loop_time)
            logger.debug("Stream FPS: %.1f", 30.0 / span)
            self._loop_time = now

    def close(self):
        if self._closed:
            return
        self._closed = True
        self._worker_stop.set()
        with self._worker_cond:
            self._pending_item = None
            self._worker_cond.notify_all()
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=2.0)
        self._worker_thread = None
        pipeline = self.pipeline
        appsrc = self.appsrc
        Gst = self._gst
        self.pipeline = None
        self.appsrc = None

        if pipeline is not None and Gst is not None:
            finalized = False
            try:
                if self._recording_enabled and appsrc is not None and self.frames_count > 0:
                    appsrc.emit("end-of-stream")
                    result = pipeline.get_bus().timed_pop_filtered(
                        6 * Gst.SECOND, Gst.MessageType.EOS | Gst.MessageType.ERROR
                    )
                    _check_gst_error(Gst, result)
                    if result is None:
                        logger.warning("Timed out waiting for MP4 EOS finalization")
                    else:
                        finalized = True
            except Exception:
                logger.warning("Failed to finalize MP4 recording cleanly", exc_info=True)
            finally:
                pipeline.set_state(Gst.State.NULL)
                if (
                    self._recording_enabled
                    and self._recording_path is not None
                    and not finalized
                    and self.frames_count == 0
                    and self._recording_path.exists()
                ):
                    try:
                        self._recording_path.unlink()
                    except OSError:
                        pass

    def __exit__(self, exc_type, exc, traceback):
        self.close()
        return False

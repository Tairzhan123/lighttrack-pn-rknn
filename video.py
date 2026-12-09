"""Read local RGB video and write timestamped H.264 on Khadas."""

from contextlib import AbstractContextManager
from pathlib import Path
import subprocess

import gi

gi.require_version("Gst", "1.0")
gi.require_version("GstVideo", "1.0")
from gi.repository import Gst, GstVideo
import numpy as np
from PIL import Image


Gst.init(None)


def check_error(message):
    if message is not None and message.type == Gst.MessageType.ERROR:
        error, _ = message.parse_error()
        raise OSError(error.message)


class Pipeline(AbstractContextManager):
    def __init__(self, description):
        self.pipeline = Gst.parse_launch(description)

    def __enter__(self):
        if self.pipeline.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
            self.pipeline.set_state(Gst.State.NULL)
            raise OSError("Could not start the video pipeline")
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.pipeline.set_state(Gst.State.NULL)


def file_video_direction(path):
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream_side_data=rotation", "-of", "default=nk=1:nw=1", str(path.resolve())],
            check=True, capture_output=True, text=True, timeout=4,
        )
        rotation = int(result.stdout.strip()) % 360
    except (OSError, ValueError, subprocess.SubprocessError):
        return "auto"
    return {90: "90l", 180: "180", 270: "90r"}.get(rotation, "auto")


class VideoInput(Pipeline):
    def __init__(self, path, *, camera=False):
        source = (
            "v4l2src name=input do-timestamp=true" if camera else
            f"uridecodebin name=input input. ! video/x-raw ! queue ! videoflip video-direction={file_video_direction(path)}"
        )
        super().__init__(
            f"{source} ! videoconvert ! video/x-raw,format=RGB "
            f"! appsink name=frames sync=false max-buffers=2 drop={'true' if camera else 'false'}"
        )
        source_element = self.pipeline.get_by_name("input")
        if camera:
            source_element.set_property("device", str(path))
        else:
            source_element.set_property("uri", Path(path).resolve().as_uri())
        self.sink = self.pipeline.get_by_name("frames")

    def read(self):
        sample = self.sink.emit("try-pull-sample", 3 * Gst.SECOND)
        if sample is None:
            check_error(self.pipeline.get_bus().pop_filtered(Gst.MessageType.ERROR))
            if self.sink.get_property("eos"):
                return None
            raise OSError("Video source stopped delivering frames")
        info = GstVideo.VideoInfo.new_from_caps(sample.get_caps())
        buffer = sample.get_buffer()
        metadata = GstVideo.buffer_get_video_meta(buffer)
        stride = metadata.stride[0] if metadata is not None else info.stride[0]
        offset = metadata.offset[0] if metadata is not None else info.offset[0]
        mapped, mapping = buffer.map(Gst.MapFlags.READ)
        if not mapped:
            raise OSError("Could not read an RGB video frame")
        try:
            pixels = np.ndarray((info.height, info.width, 3), dtype=np.uint8, buffer=mapping.data,
                                offset=offset, strides=(stride, 3, 1)).copy()
        finally:
            buffer.unmap(mapping)
        return Image.fromarray(pixels), buffer.pts, buffer.duration


class VideoOutput(Pipeline):
    def __init__(self, path, width, height, *, show=False):
        description = "appsrc name=frames format=time block=true ! tee name=out"
        if path is not None:
            encoder = "mpph264enc" if width >= 96 else "x264enc tune=zerolatency speed-preset=ultrafast"
            description += (
                " out. ! queue ! videoconvert ! video/x-raw,format=NV12 "
                f"! {encoder} ! h264parse ! mp4mux faststart=true ! filesink name=output sync=false"
            )
        if show:
            description += (
                " out. ! queue max-size-buffers=3 leaky=downstream ! videoconvert ! autovideosink"
            )
        super().__init__(description)
        self.source = self.pipeline.get_by_name("frames")
        self.source.set_property("caps", Gst.Caps.from_string(
            f"video/x-raw,format=RGB,width={width},height={height},framerate=30/1"
        ))
        if path is not None:
            self.pipeline.get_by_name("output").set_property("location", str(path))
        self.frame_size = (width, height)
        self.first_pts = None
        self.last_pts = -1
        self.pending = None

    def write(self, frame, pts, duration):
        if frame.size != self.frame_size:
            raise ValueError("Video dimensions changed during output")
        interval = duration if duration not in (0, Gst.CLOCK_TIME_NONE) else Gst.SECOND // 30
        if pts == Gst.CLOCK_TIME_NONE:
            pts = self.first_pts + self.last_pts + interval if self.first_pts is not None else 0
        if self.first_pts is None:
            self.first_pts = pts
        relative_pts = max(self.last_pts + 1, pts - self.first_pts)
        if self.pending is not None:
            self.push(relative_pts - self.last_pts)
        padding = -3 * frame.width % 4
        if padding:
            rows = np.asarray(frame).reshape(frame.height, frame.width * 3)
            payload = np.pad(rows, ((0, 0), (0, padding))).tobytes()
        else:
            payload = frame.tobytes()
        self.pending = Gst.Buffer.new_allocate(None, len(payload), None)
        self.pending.fill(0, payload)
        self.pending.pts = relative_pts
        self.pending.duration = interval
        self.last_pts = relative_pts

    def push(self, duration):
        self.pending.duration = duration
        if self.source.emit("push-buffer", self.pending) != Gst.FlowReturn.OK:
            check_error(self.pipeline.get_bus().pop_filtered(Gst.MessageType.ERROR))
            raise OSError("Could not write a video frame")
        self.pending = None

    def __exit__(self, exc_type, exc, traceback):
        try:
            if exc_type is None:
                if self.pending is not None:
                    self.push(self.pending.duration)
                self.source.emit("end-of-stream")
                result = self.pipeline.get_bus().timed_pop_filtered(
                    6 * Gst.SECOND, Gst.MessageType.EOS | Gst.MessageType.ERROR
                )
                check_error(result)
                if result is None:
                    raise OSError("Timed out finalizing the video")
        finally:
            super().__exit__(exc_type, exc, traceback)

"""SSH-loopback live preview with in-frame RKNN confirmation."""
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.abc
import io
import json
from pathlib import Path
import signal
import sys
import threading
import time


class BlockOpenCV(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name == "cv2" or name.startswith("cv2."):
            raise RuntimeError("OpenCV is forbidden for this stream")


sys.meta_path.insert(0, BlockOpenCV())
BASE = Path("/home/khadas/lighttrack-preview-bench")
sys.path.insert(0, str(BASE / "camera-only"))

from PIL import Image
from rknnlite.api import RKNNLite
from tag_overlay import MarkerOverlay
from video import Gst, Pipeline, VideoInput

PORT = 17833
HTML = b"""<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Khadas - RKNN preview</title>
<style>body{margin:0;background:#151515;color:#fff;font:16px system-ui}
main{min-height:100vh;display:grid;place-content:center;gap:8px}
img{width:min(96vw,1280px);height:auto;display:block;background:#242424}
p{margin:0;color:#ccc}</style>
<main><p id="status">Khadas | RKNN</p><img id="view" alt="Live camera"><a href="/card.png" style="color:#afdbff">PNG</a></main>
<script>
const view=document.querySelector('#view');
function restart(){view.src='/camera.mjpg?t='+Date.now()}
view.onerror=()=>setTimeout(restart,1000);
restart();
setInterval(async()=>{try{
  const data=await (await fetch('/status',{cache:'no-store'})).json();
  document.querySelector('#status').textContent='Khadas | RKNN | FPS: '+data.fps+
     (data.visible ? ' | \u0420\u0430\u043c\u043a\u0430 \u0432\u0438\u0434\u043d\u0430' : ' | \u041f\u043e\u0438\u0441\u043a \u0444\u043e\u0442\u043e');
}catch{}},1000);
</script></html>"""
stop = threading.Event()
condition = threading.Condition()
frame = None
number = 0
frame_times = deque(maxlen=40)
changes = deque(maxlen=40)


class Camera(VideoInput):
    def __init__(self):
        Pipeline.__init__(
            self, "v4l2src device=/dev/video33 do-timestamp=true "
            "! video/x-raw,format=UYVY,width=1920,height=1080 "
            "! videoscale ! video/x-raw,width=640,height=360 "
            "! videoconvert ! video/x-raw,format=RGB "
            "! appsink name=frames sync=false max-buffers=1 drop=true"
        )
        self.sink = self.pipeline.get_by_name("frames")


def capture():
    global frame, number
    runtime = RKNNLite()
    overlay = None
    try:
        if runtime.load_rknn(str(BASE / "mobilenet_v1.rknn")) != 0 or runtime.init_runtime() != 0:
            raise RuntimeError("RKNN startup failed")
        overlay = MarkerOverlay(runtime)
        previous_visible = False
        segment = None
        with Camera() as camera:
            while not stop.is_set():
                sample = camera.read()
                received = time.monotonic_ns()
                if sample is None:
                    break
                image, pts, _ = sample
                clock = camera.pipeline.get_clock()
                if segment is None:
                    event = camera.sink.get_static_pad("sink").get_sticky_event(Gst.EventType.SEGMENT, 0)
                    if event is not None:
                        segment = event.parse_segment()
                running_pts = segment.to_running_time(Gst.Format.TIME, pts) if (
                    segment is not None and pts != Gst.CLOCK_TIME_NONE
                ) else Gst.CLOCK_TIME_NONE
                stamp = 0
                if clock is not None and running_pts != Gst.CLOCK_TIME_NONE:
                    age = clock.get_time() - camera.pipeline.get_base_time() - running_pts
                    if 0 <= age <= 1_500_000_000:
                        stamp = received - age
                visible = overlay.draw(image)
                overlay_ready = time.monotonic_ns()
                payload = io.BytesIO()
                image.save(payload, format="JPEG", quality=78)
                ready = time.monotonic_ns()
                with condition:
                    number += 1
                    frame = (payload.getvalue(), stamp, ready, visible, received, overlay_ready)
                    frame_times.append(ready)
                    if visible != previous_visible:
                        event = [number, visible, ready]
                        changes.append(event)
                        print(json.dumps(event), flush=True)
                    previous_visible = visible
                    condition.notify_all()
    except Exception as exc:
        print(f"Capture failed: {exc}", flush=True)
        stop.set()
    finally:
        if overlay is not None:
            overlay.close()
        runtime.release()


class Handler(BaseHTTPRequestHandler):
    def send_data(self, kind, content):
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        path = self.path.partition("?")[0]
        if path == "/":
            self.send_data("text/html; charset=utf-8", HTML)
        elif path == "/card.png":
            self.send_data("image/png", Path("tag-card.png").read_bytes())
        elif path == "/clock":
            self.send_data("text/plain", str(time.monotonic_ns()).encode())
        elif path == "/status":
            with condition:
                fps = (len(frame_times)-1) * 1e9 / (frame_times[-1]-frame_times[0]) if len(frame_times)>1 else 0
                status = json.dumps(dict(frames=number, fps=round(fps, 2),
                                         visible=bool(frame and frame[3]), changes=list(changes)))
            self.send_data("application/json", status.encode())
        elif path == "/camera.mjpg":
            self.send_stream()
        else:
            self.send_error(404)

    def send_stream(self):
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=khadas-frame")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.connection.settimeout(4)
        seen = 0
        try:
            while not stop.is_set():
                with condition:
                    condition.wait_for(lambda: number != seen or stop.is_set(), timeout=2)
                    if stop.is_set() or number == seen:
                        continue
                    seen = number
                    payload, stamp, ready, visible, received, overlay_ready = frame
                self.wfile.write(
                    f"--khadas-frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(payload)}\r\n"
                    f"X-Frame: {seen}\r\nX-Capture: {stamp}\r\nX-Ready: {ready}\r\n"
                    f"X-Visible: {int(visible)}\r\nX-Read: {received}\r\nX-Overlay: {overlay_ready}\r\n\r\n".encode()
                )
                self.wfile.write(payload)
                self.wfile.write(b"\r\n")
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass

    def log_message(self, *_args):
        pass


def stop_server(*_args):
    stop.set()


signal.signal(signal.SIGTERM, stop_server)
signal.signal(signal.SIGINT, stop_server)
with ThreadingHTTPServer(("127.0.0.1", PORT), Handler) as server:
    server.timeout = 0.5
    thread = threading.Thread(target=capture, daemon=True)
    thread.start()
    try:
        while not stop.is_set():
            server.handle_request()
    finally:
        stop.set()
        thread.join(timeout=4)

"""Non-blocking loopback MJPEG preview server with interactive browser ROI selection (zero OpenCV)."""

from collections import deque
from contextlib import AbstractContextManager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import logging
import threading
import time

logger = logging.getLogger(__name__)

HTML_PAGE = b"""<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Khadas - LightTrack RKNN Preview</title>
<style>
  *{box-sizing:border-box}
  body{margin:0;background:#111;color:#eee;font:14px/1.4 system-ui,-apple-system,sans-serif}
  main{min-height:100vh;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:10px;padding:12px}
  .bar{display:flex;flex-wrap:wrap;align-items:center;gap:12px;width:min(96vw,1280px);justify-content:space-between}
  #status{margin:0;color:#d0d8e0;font-family:ui-monospace,SFMono-Regular,monospace}
  .controls{display:flex;gap:8px;align-items:center}
  button{background:#2a3340;color:#fff;border:1px solid #445266;border-radius:6px;padding:6px 12px;cursor:pointer;font-size:13px}
  button:hover{background:#38465a}
  .stage{position:relative;width:min(96vw,1280px);user-select:none;touch-action:none;background:#1d1d1d;border:1px solid #2b2b2b;border-radius:6px;overflow:hidden}
  #view{width:100%;height:auto;display:block;pointer-events:none}
  #overlay{position:absolute;inset:0;width:100%;height:100%;cursor:crosshair}
  .hint{margin:0;color:#8f9ba8;font-size:12px}
</style>
<main>
  <div class="bar">
    <p id="status">Khadas | LightTrack RKNN</p>
    <div class="controls">
      <button id="resetBtn" type="button">Reset ROI</button>
    </div>
  </div>
  <div class="stage" id="stage">
    <img id="view" alt="Live camera">
    <canvas id="overlay"></canvas>
  </div>
  <p class="hint">Drag a rectangle on the video to initialize LightTrack on RK3588 NPU.</p>
</main>
<script>
const view=document.querySelector('#view');
const canvas=document.querySelector('#overlay');
const ctx=canvas.getContext('2d');
function restart(){view.src='/camera.mjpg?t='+Date.now()}
view.onerror=()=>setTimeout(restart,1000);
restart();

let dragging=false, sx=0, sy=0, cx=0, cy=0;
function syncCanvas(){
  const r=view.getBoundingClientRect();
  if(r.width>0 && r.height>0 && (canvas.width!==Math.round(r.width) || canvas.height!==Math.round(r.height))){
    canvas.width=Math.round(r.width);
    canvas.height=Math.round(r.height);
  }
}
function drawSelection(){
  syncCanvas();
  ctx.clearRect(0,0,canvas.width,canvas.height);
  if(!dragging) return;
  const x=Math.min(sx,cx), y=Math.min(sy,cy), w=Math.abs(cx-sx), h=Math.abs(cy-sy);
  ctx.strokeStyle='#39ff6a';
  ctx.lineWidth=2;
  ctx.strokeRect(x,y,w,h);
  ctx.fillStyle='rgba(57,255,106,0.14)';
  ctx.fillRect(x,y,w,h);
}
function relPos(e){
  const r=canvas.getBoundingClientRect();
  return [Math.max(0,Math.min(r.width,e.clientX-r.left)), Math.max(0,Math.min(r.height,e.clientY-r.top))];
}
canvas.addEventListener('pointerdown',e=>{
  syncCanvas();
  [sx,sy]=relPos(e); cx=sx; cy=sy; dragging=true;
  canvas.setPointerCapture(e.pointerId);
  drawSelection();
});
canvas.addEventListener('pointermove',e=>{
  if(!dragging) return;
  [cx,cy]=relPos(e);
  drawSelection();
});
canvas.addEventListener('pointerup',async e=>{
  if(!dragging) return;
  dragging=false;
  [cx,cy]=relPos(e);
  const w=Math.abs(cx-sx), h=Math.abs(cy-sy);
  const x=Math.min(sx,cx), y=Math.min(sy,cy);
  ctx.clearRect(0,0,canvas.width,canvas.height);
  if(w>=10 && h>=10 && canvas.width>0 && canvas.height>0){
    try{
      await fetch('/roi',{
        method:'POST',
        headers:{'Content-Type':'application/json'},
        body:JSON.stringify({nx:x/canvas.width, ny:y/canvas.height, nw:w/canvas.width, nh:h/canvas.height})
      });
    }catch{}
  }
});
document.querySelector('#resetBtn').addEventListener('click',async()=>{
  try{ await fetch('/stop',{method:'POST'}); }catch{}
});

setInterval(async()=>{try{
  const data=await (await fetch('/status',{cache:'no-store'})).json();
  const score=(data.score!==undefined && data.score!==null) ? ' | cls: '+Number(data.score).toFixed(2) : '';
  const sep=(data.peak_separation!==undefined && data.peak_separation!==null) ? ' | sep: '+Number(data.peak_separation).toFixed(2) : '';
  const tpl=(data.active_template_index!==undefined && data.active_template_index!==null) ? ' | tpl: '+(data.active_template_index===0?'init':'ema') : '';
  const rec=data.recovery_scan ? ' | SPIRAL' : '';
  const ms=(data.track_ms!==undefined && data.track_ms!==null) ? ' | NPU: '+Number(data.track_ms).toFixed(1)+'ms' : '';
  document.querySelector('#status').textContent=
    'Khadas RK3588 | FPS: '+data.fps+
    ' | Frames: '+data.frames+
    (data.state ? ' | '+data.state : '')+
    rec+score+sep+tpl+ms;
}catch{}},500);
</script></html>"""


class _DaemonThreadingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class MjpegPreviewServer(AbstractContextManager):
    """Thread-safe, non-blocking MJPEG server with bounded shutdown and accurate FPS."""

    def __init__(
        self,
        host="127.0.0.1",
        port=17833,
        *,
        jpeg_quality=78,
        stale_fps_s=1.5,
        max_encode_fps=20.0,
        on_roi=None,
        on_stop=None,
    ):
        self.host = str(host)
        self.port = int(port)
        self.jpeg_quality = int(jpeg_quality)
        self.stale_fps_s = float(stale_fps_s)
        self.max_encode_fps = float(max_encode_fps)
        self._on_roi = on_roi
        self._on_stop = on_stop

        self._stop = threading.Event()
        self._input_cond = threading.Condition()
        self._pending_frame = None
        self._pending_meta = None
        self._last_encode_submit = 0.0

        self._output_cond = threading.Condition()
        self._latest_packet = None
        self._frame_seq = 0
        self._pipeline_seq = 0
        self._active_clients = 0
        self._frame_times = deque(maxlen=60)
        self._status_meta = {"state": None, "tracking": False, "score": None, "track_ms": None}

        self._server = None
        self._http_thread = None
        self._encoder_thread = None
        self._started = False

    @property
    def bound_port(self):
        if self._server is None:
            return self.port
        return self._server.server_address[1]

    def start(self):
        if self._started:
            return self
        owner = self

        class PreviewHandler(BaseHTTPRequestHandler):
            def _send_bytes(self, content_type, payload, code=200):
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(payload)

            def do_GET(self):
                path = self.path.partition("?")[0]
                if path == "/":
                    self._send_bytes("text/html; charset=utf-8", HTML_PAGE)
                elif path == "/clock":
                    self._send_bytes("text/plain", str(time.monotonic_ns()).encode())
                elif path == "/status":
                    payload = json.dumps(owner.status_snapshot()).encode("utf-8")
                    self._send_bytes("application/json", payload)
                elif path == "/camera.mjpg":
                    self._send_stream()
                else:
                    self.send_error(404)

            def do_POST(self):
                path = self.path.partition("?")[0]
                length = int(self.headers.get("Content-Length", "0") or 0)
                body = self.rfile.read(min(length, 4096)) if length > 0 else b""
                if path == "/roi":
                    if owner._on_roi is None:
                        self._send_bytes("application/json", b'{"ok":false,"error":"roi disabled"}', code=404)
                        return
                    try:
                        data = json.loads(body.decode("utf-8"))
                        owner._on_roi(data)
                        self._send_bytes("application/json", b'{"ok":true}')
                    except Exception as exc:
                        payload = json.dumps({"ok": False, "error": str(exc)}).encode("utf-8")
                        self._send_bytes("application/json", payload, code=400)
                elif path == "/stop":
                    if owner._on_stop is not None:
                        owner._on_stop()
                    self._send_bytes("application/json", b'{"ok":true}')
                else:
                    self.send_error(404)

            def _send_stream(self):
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=lighttrack-frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.connection.settimeout(4.0)
                seen = 0
                with owner._output_cond:
                    owner._active_clients += 1
                try:
                    while not owner._stop.is_set():
                        with owner._output_cond:
                            owner._output_cond.wait_for(
                                lambda: owner._frame_seq != seen or owner._stop.is_set(),
                                timeout=1.0,
                            )
                            if owner._stop.is_set() or owner._frame_seq == seen:
                                continue
                            seen = owner._frame_seq
                            packet = owner._latest_packet
                        if packet is None:
                            continue
                        jpeg_bytes, capture_ns, ready_ns, meta = packet
                        header = (
                            f"--lighttrack-frame\r\n"
                            f"Content-Type: image/jpeg\r\n"
                            f"Content-Length: {len(jpeg_bytes)}\r\n"
                            f"X-Frame: {seen}\r\n"
                            f"X-Capture: {capture_ns}\r\n"
                            f"X-Ready: {ready_ns}\r\n"
                            f"X-Tracking: {int(bool(meta.get('tracking')))}\r\n"
                            f"\r\n"
                        ).encode("ascii")
                        # Single write avoids Nagle / delayed-ACK stalls on loopback/SSH.
                        self.wfile.write(header + jpeg_bytes + b"\r\n")
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError, OSError):
                    pass
                finally:
                    with owner._output_cond:
                        owner._active_clients = max(0, owner._active_clients - 1)

            def log_message(self, *_args):
                return None

        self._server = _DaemonThreadingHTTPServer((self.host, self.port), PreviewHandler)
        self._server.timeout = 0.5
        self._started = True
        self._encoder_thread = threading.Thread(
            target=self._encoder_loop, name="mjpeg-encoder", daemon=True
        )
        self._http_thread = threading.Thread(
            target=self._server.serve_forever, kwargs={"poll_interval": 0.25}, name="mjpeg-http", daemon=True
        )
        self._encoder_thread.start()
        self._http_thread.start()
        logger.info("Browser MJPEG preview listening on http://%s:%d/", self.host, self.bound_port)
        return self

    def publish(
        self,
        frame,
        *,
        is_bgr=True,
        capture_ns=0,
        state=None,
        tracking=False,
        score=None,
        track_ms=None,
        peak_separation=None,
        active_template_index=None,
        recovery_scan=False,
    ):
        """Queue the newest frame for JPEG encoding without blocking the caller."""
        if not self._started or self._stop.is_set():
            return
        meta = {
            "is_bgr": bool(is_bgr),
            "capture_ns": int(capture_ns or 0),
            "state": state,
            "tracking": bool(tracking),
            "score": score,
            "track_ms": track_ms,
            "peak_separation": peak_separation,
            "active_template_index": active_template_index,
            "recovery_scan": bool(recovery_scan),
        }
        # Always measure true pipeline FPS regardless of browser MJPEG encode throttle.
        now_ns = time.monotonic_ns()
        with self._output_cond:
            has_clients = self._active_clients > 0
            self._pipeline_seq += 1
            self._frame_times.append(now_ns)
            self._status_meta = {
                "state": state,
                "tracking": bool(tracking),
                "score": score,
                "track_ms": track_ms,
                "peak_separation": peak_separation,
                "active_template_index": active_template_index,
                "recovery_scan": bool(recovery_scan),
            }
            if not has_clients:
                self._frame_seq += 1
                return
        # Throttle CPU JPEG encoding (e.g. 20 FPS) so browser preview never steals GIL/cache
        # from the 60 FPS LightTrack + EKF + PN flight control loop.
        now_s = now_ns / 1e9
        min_interval = (1.0 / self.max_encode_fps) if self.max_encode_fps > 0 else 0.0
        if min_interval > 0.0 and (now_s - self._last_encode_submit) < min_interval:
            return
        self._last_encode_submit = now_s
        with self._input_cond:
            self._pending_frame = frame
            self._pending_meta = meta
            self._input_cond.notify()

    def publish_jpeg(
        self,
        jpeg_bytes,
        *,
        capture_ns=0,
        state=None,
        tracking=False,
        score=None,
        track_ms=None,
        peak_separation=None,
        active_template_index=None,
        recovery_scan=False,
        _from_encoder=False,
    ):
        """Publish pre-encoded JPEG bytes directly (useful for tests or external encoders)."""
        if self._stop.is_set():
            return
        ready_ns = time.monotonic_ns()
        meta = {
            "state": state,
            "tracking": bool(tracking),
            "score": score,
            "track_ms": track_ms,
            "peak_separation": peak_separation,
            "active_template_index": active_template_index,
            "recovery_scan": bool(recovery_scan),
        }
        with self._output_cond:
            self._frame_seq += 1
            self._latest_packet = (bytes(jpeg_bytes), int(capture_ns or 0), ready_ns, meta)
            if not _from_encoder:
                self._pipeline_seq += 1
                self._frame_times.append(ready_ns)
                self._status_meta = meta
            self._output_cond.notify_all()

    def _encode_jpeg(self, frame, is_bgr):
        from PIL import Image
        import numpy as np

        if isinstance(frame, Image.Image):
            rgb_image = frame if frame.mode == "RGB" else frame.convert("RGB")
        else:
            arr = np.asarray(frame)
            if is_bgr and arr.ndim == 3 and arr.shape[2] == 3 and arr.dtype == np.uint8:
                # Zero-copy raw BGR buffer avoids a 28 ms GIL-holding Python copy on 720p.
                contig = np.ascontiguousarray(arr)
                h, w = contig.shape[:2]
                rgb_image = Image.frombuffer("RGB", (w, h), contig, "raw", "BGR", 0, 1)
            else:
                if is_bgr and arr.ndim == 3 and arr.shape[2] == 3:
                    arr = arr[..., ::-1]
                rgb_image = Image.fromarray(arr)
        buf = io.BytesIO()
        rgb_image.save(buf, format="JPEG", quality=self.jpeg_quality)
        return buf.getvalue()

    def _encoder_loop(self):
        while not self._stop.is_set():
            with self._input_cond:
                self._input_cond.wait_for(
                    lambda: self._pending_frame is not None or self._stop.is_set(),
                    timeout=0.5,
                )
                if self._stop.is_set() or self._pending_frame is None:
                    continue
                frame = self._pending_frame
                meta = self._pending_meta
                self._pending_frame = None
                self._pending_meta = None
            try:
                jpeg_bytes = self._encode_jpeg(frame, meta["is_bgr"])
                self.publish_jpeg(
                    jpeg_bytes,
                    capture_ns=meta["capture_ns"],
                    state=meta["state"],
                    tracking=meta["tracking"],
                    score=meta["score"],
                    track_ms=meta["track_ms"],
                    peak_separation=meta.get("peak_separation"),
                    active_template_index=meta.get("active_template_index"),
                    recovery_scan=meta.get("recovery_scan", False),
                    _from_encoder=True,
                )
            except Exception:
                logger.warning("MJPEG frame encoding failed", exc_info=True)

    def status_snapshot(self):
        now_ns = time.monotonic_ns()
        with self._output_cond:
            fps = 0.0
            if len(self._frame_times) > 1:
                age_s = (now_ns - self._frame_times[-1]) / 1e9
                span_ns = self._frame_times[-1] - self._frame_times[0]
                if age_s <= self.stale_fps_s and span_ns > 0:
                    fps = (len(self._frame_times) - 1) * 1e9 / span_ns
            return {
                "frames": self._pipeline_seq,
                "fps": round(fps, 2),
                "state": self._status_meta.get("state"),
                "tracking": bool(self._status_meta.get("tracking", False)),
                "score": self._status_meta.get("score"),
                "track_ms": self._status_meta.get("track_ms"),
                "peak_separation": self._status_meta.get("peak_separation"),
                "active_template_index": self._status_meta.get("active_template_index"),
                "recovery_scan": bool(self._status_meta.get("recovery_scan", False)),
            }

    def close(self):
        if self._stop.is_set():
            return
        self._stop.set()
        with self._input_cond:
            self._pending_frame = None
            self._input_cond.notify_all()
        with self._output_cond:
            self._output_cond.notify_all()
        server = self._server
        self._server = None
        if server is not None:
            try:
                server.shutdown()
            except Exception:
                logger.debug("Ignoring HTTP server shutdown error", exc_info=True)
            try:
                server.server_close()
            except Exception:
                logger.debug("Ignoring HTTP server close error", exc_info=True)
        for thread in (self._encoder_thread, self._http_thread):
            if thread is not None and thread.is_alive():
                thread.join(timeout=2.0)

    def __exit__(self, exc_type, exc, traceback):
        self.close()
        return False

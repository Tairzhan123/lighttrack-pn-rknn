"""Standalone interactive live browser preview for LightTrack RKNN (zero OpenCV, no MAVLink)."""

import argparse
import importlib.abc
import logging
from pathlib import Path
import signal
import sys
import threading
import time


class _BlockOpenCV(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "cv2" or fullname.startswith("cv2."):
            raise RuntimeError("OpenCV (cv2) is forbidden in live_preview")
        return None


sys.meta_path.insert(0, _BlockOpenCV())
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from lighttrack_control.config import (
    CameraConfig,
    ImageProcessingConfig,
    TrackerGuardConfig,
    TrackerPolicyConfig,
    VideoConfig,
)
from lighttrack_control.experimental.tracker_guard import GuardedTracker
from lighttrack_control.infrastructure.image_ops import ImageOperations
from lighttrack_control.infrastructure.inference.lighttrack import Lighttrack
from lighttrack_control.infrastructure.mjpeg_preview import MjpegPreviewServer
from lighttrack_control.infrastructure.rga import RgaCapture

logger = logging.getLogger("live_preview")


def _draw_box_bgr(frame, cx, cy, w, h, color_bgr, thickness=3):
    """Fast pure-NumPy axis-aligned rectangle drawing directly on a BGR frame."""
    fh, fw = frame.shape[:2]
    x0 = max(0, min(fw - 1, int(round(cx - w / 2.0))))
    y0 = max(0, min(fh - 1, int(round(cy - h / 2.0))))
    x1 = max(0, min(fw - 1, int(round(cx + w / 2.0))))
    y1 = max(0, min(fh - 1, int(round(cy + h / 2.0))))
    if x1 <= x0 or y1 <= y0:
        return
    t = max(1, int(thickness))
    frame[y0 : min(fh, y0 + t), x0 : x1 + 1] = color_bgr
    frame[max(0, y1 - t + 1) : y1 + 1, x0 : x1 + 1] = color_bgr
    frame[y0 : y1 + 1, x0 : min(fw, x0 + t)] = color_bgr
    frame[y0 : y1 + 1, max(0, x1 - t + 1) : x1 + 1] = color_bgr


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=33)
    parser.add_argument("--cam-width", type=int, default=1920)
    parser.add_argument("--cam-height", type=int, default=1080)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--pixel-format", default="UYVY", choices=("UYVY", "YUYV", "NV12"))
    parser.add_argument("--z-model", required=True, type=Path)
    parser.add_argument("--x-model", required=True, type=Path)
    parser.add_argument("--rga-lib", default="build/liblighttrack_rga.so", type=Path)
    parser.add_argument("--z-core", default="NPU_CORE_1")
    parser.add_argument("--x-core", default="NPU_CORE_0")
    parser.add_argument("--even", type=int, default=1, choices=(0, 1))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=17833)
    parser.add_argument("--quality", type=int, default=75)
    parser.add_argument("--guard", dest="guard", action="store_true", default=False)
    parser.add_argument("--no-guard", dest="guard", action="store_false")
    parser.add_argument("--no-peak-gate", dest="peak_gate", action="store_false", default=True)
    parser.add_argument("--no-template-memory", dest="template_memory", action="store_false", default=True)
    parser.add_argument("--no-log-filter", dest="log_filter", action="store_false", default=True)
    parser.add_argument("--no-spiral-recovery", dest="spiral_recovery", action="store_false", default=True)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    stop = threading.Event()
    roi_lock = threading.Lock()
    pending_roi = {"box": None, "reset": False}

    def on_roi(data):
        nx = float(data["nx"])
        ny = float(data["ny"])
        nw = float(data["nw"])
        nh = float(data["nh"])
        w = max(12.0, min(float(args.width), nw * args.width))
        h = max(12.0, min(float(args.height), nh * args.height))
        cx = max(w / 2.0, min(args.width - w / 2.0, (nx + nw / 2.0) * args.width))
        cy = max(h / 2.0, min(args.height - h / 2.0, (ny + nh / 2.0) * args.height))
        with roi_lock:
            pending_roi["box"] = (cx, cy, w, h)
            pending_roi["reset"] = False
        logger.info("Queued ROI: center=(%.1f, %.1f) size=(%.1f, %.1f)", cx, cy, w, h)

    def on_stop():
        with roi_lock:
            pending_roi["box"] = None
            pending_roi["reset"] = True
        logger.info("Tracking reset requested")

    def handle_sig(*_args):
        stop.set()

    signal.signal(signal.SIGINT, handle_sig)
    signal.signal(signal.SIGTERM, handle_sig)

    image_ops = ImageOperations(
        ImageProcessingConfig(
            backend="rga",
            rga_library=str(args.rga_lib.resolve()),
            allow_cpu_fallback=True,
        )
    )
    cam_cfg = CameraConfig(
        device=args.device,
        width=args.cam_width,
        height=args.cam_height,
        fps=args.fps,
        pixel_format=args.pixel_format,
    )
    vid_cfg = VideoConfig(width=args.width, height=args.height)

    policy = TrackerPolicyConfig(
        peak_separation_enabled=args.peak_gate,
        template_memory_enabled=args.template_memory,
        log_box_filter_enabled=args.log_filter,
        spiral_recovery_enabled=args.spiral_recovery,
    )
    cap = RgaCapture(cam_cfg, vid_cfg, image_ops.engine)
    state = None
    try:
        with MjpegPreviewServer(
            host=args.host,
            port=args.port,
            jpeg_quality=args.quality,
            on_roi=on_roi,
            on_stop=on_stop,
        ).start() as preview, Lighttrack(
            str(args.z_model),
            str(args.x_model),
            even=args.even,
            image_ops=image_ops,
            z_core_mask=args.z_core,
            x_core_mask=args.x_core,
            emit_debug_crops=False,
            policy=policy,
        ) as tracker:
            if args.guard:
                tracker.box_guard = GuardedTracker(TrackerGuardConfig(enabled=True))
            logger.info(
                "Live preview ready on http://%s:%d/ (guard=%s, peak=%s, tpl_mem=%s, log_kf=%s, spiral=%s)",
                args.host,
                preview.bound_port,
                args.guard,
                policy.peak_separation_enabled,
                policy.template_memory_enabled,
                policy.log_box_filter_enabled,
                policy.spiral_recovery_enabled,
            )

            prev_status = None
            while not stop.is_set():
                frame, meta = cap.read()
                now = time.monotonic()
                capture_ns = int(meta.get("frame_dequeued_monotonic", now) * 1e9)

                with roi_lock:
                    new_box = pending_roi["box"]
                    do_reset = pending_roi["reset"]
                    pending_roi["box"] = None
                    pending_roi["reset"] = False

                if do_reset:
                    state = None
                    prev_status = None

                track_ms = None
                score = None
                peak_sep = None
                tpl_idx = None
                recovery_scan = False
                status_label = "IDLE (drag box)"

                if new_box is not None:
                    t0 = time.monotonic()
                    cx, cy, w, h = new_box
                    state = tracker.init(
                        frame, np.array([cx, cy]), np.array([w, h]), timestamp=now, input_is_bgr=True
                    )
                    track_ms = (time.monotonic() - t0) * 1000.0
                    score = float(state.get("cls_score", 1.0))
                    peak_sep = state.get("peak_separation")
                    tpl_idx = state.get("active_template_index")
                    recovery_scan = bool(state.get("recovery_scan", False))
                    status_label = state.get("tracker_status", "TRACKING")
                    prev_status = status_label
                elif state is not None:
                    t0 = time.monotonic()
                    state = tracker.track(state, frame, timestamp=now, input_is_bgr=True)
                    track_ms = (time.monotonic() - t0) * 1000.0
                    score = float(state.get("cls_score", 0.0))
                    peak_sep = state.get("peak_separation")
                    tpl_idx = state.get("active_template_index")
                    recovery_scan = bool(state.get("recovery_scan", False))
                    status_label = state.get("tracker_status", "TRACKING")
                    if status_label != prev_status:
                        logger.info(
                            "Status %s -> %s (cls=%.2f, sep=%.2f, anomaly=%s, rec=%s)",
                            prev_status,
                            status_label,
                            score,
                            float(peak_sep or 0.0),
                            state.get("tracking_anomaly"),
                            recovery_scan,
                        )
                        prev_status = status_label

                if state is not None:
                    cx, cy = state["target_pos"]
                    bw, bh = state["target_sz"]
                    color = (
                        (50, 235, 50)
                        if status_label == "TRACKING"
                        else (0, 220, 255)
                        if status_label == "UNCERTAIN"
                        else (40, 40, 240)
                    )
                    _draw_box_bgr(frame, cx, cy, bw, bh, color_bgr=color, thickness=3)

                preview.publish(
                    frame,
                    is_bgr=True,
                    capture_ns=capture_ns,
                    state=status_label,
                    tracking=state is not None,
                    score=score,
                    track_ms=track_ms,
                    peak_separation=peak_sep,
                    active_template_index=tpl_idx,
                    recovery_scan=recovery_scan,
                )
    finally:
        cap.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

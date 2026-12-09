"""Diagnostic presentation separated from state estimation (pure Pillow/NumPy, zero OpenCV).

Fast path: never converts the full 720p BGR frame to Pillow RGB. Static badges/labels are
cached as small premultiplied RGBA sprites, dynamic numbers rasterize only their tiny
bounding box with a cached font, and boxes/EKF contours draw directly onto the BGR array.
"""

from functools import lru_cache
import math
import time
import numpy as np


@lru_cache(maxsize=16)
def _load_font(size):
    from PIL import ImageFont

    try:
        return ImageFont.load_default(size=int(size))
    except TypeError:
        return ImageFont.load_default()


def _bgr_to_rgb(color):
    return (int(color[2]), int(color[1]), int(color[0]))


def _rasterize_outlined_text(text, color_bgr, size):
    """Render outlined text into a compact (bgr_u8, alpha_f32_3d) sprite."""
    from PIL import Image, ImageDraw

    font = _load_font(size)
    pad = 2
    probe = ImageDraw.Draw(Image.new("RGBA", (1, 1), (0, 0, 0, 0)))
    try:
        bbox = probe.textbbox((pad, pad), text, font=font, stroke_width=1)
        use_stroke = True
    except TypeError:
        bbox = probe.textbbox((pad, pad), text, font=font)
        use_stroke = False

    w = max(1, int(bbox[2]) + pad + 1)
    h = max(1, int(bbox[3]) + pad + 1)
    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    fill = _bgr_to_rgb(color_bgr) + (255,)
    if use_stroke:
        draw.text(
            (pad, pad),
            text,
            fill=fill,
            font=font,
            stroke_width=1,
            stroke_fill=(0, 0, 0, 255),
        )
    else:
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx or dy:
                    draw.text((pad + dx, pad + dy), text, fill=(0, 0, 0, 255), font=font)
        draw.text((pad, pad), text, fill=fill, font=font)

    rgba = np.asarray(canvas, dtype=np.uint8)
    bgr = np.ascontiguousarray(rgba[:, :, 2::-1])
    alpha = rgba[:, :, 3]
    mask = alpha > 0
    return bgr, alpha, mask, pad


@lru_cache(maxsize=256)
def _cached_text_sprite(text, color_bgr, size):
    return _rasterize_outlined_text(text, color_bgr, size)


def _stamp_text_bgr(out_bgr, position, text, color_bgr, *, size=18, cache=True):
    if not text:
        return
    key_color = (int(color_bgr[0]), int(color_bgr[1]), int(color_bgr[2]))
    if cache:
        bgr, alpha, mask, pad = _cached_text_sprite(str(text), key_color, int(size))
    else:
        bgr, alpha, mask, pad = _rasterize_outlined_text(str(text), key_color, int(size))

    fh, fw = out_bgr.shape[:2]
    sh, sw = bgr.shape[:2]
    x0 = int(position[0]) - pad
    y0 = int(position[1]) - pad
    x1 = x0 + sw
    y1 = y0 + sh

    sx0 = max(0, -x0)
    sy0 = max(0, -y0)
    dx0 = max(0, x0)
    dy0 = max(0, y0)
    dx1 = min(fw, x1)
    dy1 = min(fh, y1)
    if dx1 <= dx0 or dy1 <= dy0:
        return
    sx1 = sx0 + (dx1 - dx0)
    sy1 = sy0 + (dy1 - dy0)

    sub_mask = mask[sy0:sy1, sx0:sx1]
    if not np.any(sub_mask):
        return
    roi = out_bgr[dy0:dy1, dx0:dx1]
    sub_alpha = alpha[sy0:sy1, sx0:sx1]
    sub_bgr = bgr[sy0:sy1, sx0:sx1]

    # Fast integer alpha blend only on non-transparent pixels.
    a = sub_alpha[sub_mask].astype(np.uint16)[:, None]
    inv = 255 - a
    roi[sub_mask] = ((sub_bgr[sub_mask].astype(np.uint16) * a + roi[sub_mask].astype(np.uint16) * inv + 127) // 255).astype(np.uint8)


def _draw_rect_bgr(out_bgr, p1, p2, color_bgr, width=2):
    fh, fw = out_bgr.shape[:2]
    x0 = max(0, min(fw - 1, int(min(p1[0], p2[0]))))
    y0 = max(0, min(fh - 1, int(min(p1[1], p2[1]))))
    x1 = max(0, min(fw - 1, int(max(p1[0], p2[0]))))
    y1 = max(0, min(fh - 1, int(max(p1[1], p2[1]))))
    if x1 <= x0 or y1 <= y0:
        return
    t = max(1, int(width))
    c = (int(color_bgr[0]), int(color_bgr[1]), int(color_bgr[2]))
    out_bgr[y0 : min(fh, y0 + t), x0 : x1 + 1] = c
    out_bgr[max(0, y1 - t + 1) : y1 + 1, x0 : x1 + 1] = c
    out_bgr[y0 : y1 + 1, x0 : min(fw, x0 + t)] = c
    out_bgr[y0 : y1 + 1, max(0, x1 - t + 1) : x1 + 1] = c


def _draw_segment_bgr(out_bgr, p1, p2, color_bgr, width=2):
    fh, fw = out_bgr.shape[:2]
    x0, y0 = int(p1[0]), int(p1[1])
    x1, y1 = int(p2[0]), int(p2[1])
    if (x0 < 0 and x1 < 0) or (x0 >= fw and x1 >= fw) or (y0 < 0 and y1 < 0) or (y0 >= fh and y1 >= fh):
        return
    steps = max(abs(x1 - x0), abs(y1 - y0))
    if steps == 0:
        if 0 <= x0 < fw and 0 <= y0 < fh:
            out_bgr[y0, x0] = color_bgr
        return
    xs = np.rint(np.linspace(x0, x1, steps + 1)).astype(np.int32)
    ys = np.rint(np.linspace(y0, y1, steps + 1)).astype(np.int32)
    valid = (xs >= 0) & (xs < fw) & (ys >= 0) & (ys < fh)
    xs = xs[valid]
    ys = ys[valid]
    if xs.size == 0:
        return
    c = (int(color_bgr[0]), int(color_bgr[1]), int(color_bgr[2]))
    out_bgr[ys, xs] = c
    if width >= 2:
        xs1 = np.minimum(fw - 1, xs + 1)
        ys1 = np.minimum(fh - 1, ys + 1)
        out_bgr[ys, xs1] = c
        out_bgr[ys1, xs] = c


def _draw_circle_outline_bgr(out_bgr, cx, cy, radius, color_bgr, width=2):
    angles = np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False)
    pts = [(int(round(cx + radius * math.cos(a))), int(round(cy + radius * math.sin(a)))) for a in angles]
    for i in range(len(pts)):
        _draw_segment_bgr(out_bgr, pts[i], pts[(i + 1) % len(pts)], color_bgr, width=width)


def _add_border_bgr(image_bgr, border=2, color_bgr=(0, 255, 0)):
    h, w, c = image_bgr.shape
    out = np.empty((h + 2 * border, w + 2 * border, c), dtype=image_bgr.dtype)
    out[:, :, :] = color_bgr
    out[border : border + h, border : border + w, :] = image_bgr
    return out


def draw_tracker_guard_badge(frame_bgr, enabled):
    """Draw the bottom-right TRACKER GUARD badge using a cached sprite (sub-millisecond)."""
    arr = np.asarray(frame_bgr)
    if arr.ndim != 3 or arr.shape[2] != 3:
        return arr
    h, w = arr.shape[:2]
    label = "ENABLED" if enabled else "DISABLED"
    text = f"TRACKER GUARD: {label}"
    color_bgr = (0, 255, 0) if enabled else (0, 255, 255)
    sprite_bgr, _, _, pad = _cached_text_sprite(text, color_bgr, 16)
    text_w = sprite_bgr.shape[1] - 2 * pad
    x0 = max(0, min(w - 1, w - text_w - 40))
    y0 = max(0, min(h - 1, h - 38))
    out = arr if arr.flags.writeable else arr.copy()
    _stamp_text_bgr(out, (x0, y0), text, color_bgr, size=16, cache=True)
    return out


class EstimationOverlay:
    """Renders tracker/EKF/guard/logging diagnostics directly onto BGR frames without OpenCV."""

    def __init__(self, *, static_debug=False, image_ops=None):
        self.static_debug = static_debug
        self.image_ops = image_ops

    def _preview_bgr(self, image):
        arr = np.asarray(image)
        if arr.ndim == 3 and arr.shape[2] == 3:
            # Anchor/crop debug thumbnails are RGB; convert to BGR for direct pasting.
            return np.ascontiguousarray(arr[..., ::-1])
        return arr

    def _preview_resize(self, image, size):
        if self.image_ops is not None:
            return self.image_ops.resize(image, size, interpolation="area")
        from PIL import Image

        return np.asarray(Image.fromarray(image).resize(size, Image.Resampling.BOX)).copy()

    def _draw_thrust_mode(self, out_bgr, height):
        mode = "STATIC DEBUG (BASE HOVER)" if self.static_debug else "REAL CONTROL"
        text = f"THRUST MODE: {mode}"
        color_bgr = (0, 255, 255) if self.static_debug else (0, 255, 0)
        _stamp_text_bgr(out_bgr, (40, max(10, height - 38)), text, color_bgr, size=18, cache=True)

    def _draw_logging_status(self, out_bgr, height, estimator):
        recorder = getattr(estimator, "flight_log", None)
        if recorder is None:
            return
        status = recorder.diagnostics()
        if not isinstance(status, dict):
            return
        state = status["state"]
        text = f"LOG: {state.replace('_', ' ').upper()}"
        color_bgr = (0, 255, 0) if state == "recording" else (0, 255, 255)
        dynamic = False
        if state == "recording":
            # Quantize to 100s so the sprite cache hits 99%+ of frames (no per-frame Pillow raster).
            saved_bucket = (int(status["synced_records"]) // 100) * 100
            text += f" SAVED={saved_bucket}+"
        if (
            state in ("failed", "writer_stalled", "no_recent_records")
            or status["dropped_records"]
            or status.get("serialization_errors", 0)
        ):
            color_bgr = (0, 0, 255)
            if status["dropped_records"]:
                text += f" DROPPED={status['dropped_records']}"
                dynamic = True
            if status.get("serialization_errors", 0):
                text += f" ERRORS={status['serialization_errors']}"
                dynamic = True
        _stamp_text_bgr(out_bgr, (40, max(10, height - 66)), text, color_bgr, size=16, cache=not dynamic)

    def _draw_tracker_guard(self, out_bgr, height, state):
        health = state.get("tracking_health") if isinstance(state, dict) else None
        if health is None:
            return
        status = health["status"].upper().replace("_", " ")
        candidate = state.get("guard_candidate_box")
        if (
            not health.get("scale_valid")
            and candidate is not None
            and len(candidate) == 4
            and all(math.isfinite(v) for v in candidate)
        ):
            x, y, w, h = candidate
            p1 = (int(max(-100000, min(100000, x - w / 2))), int(max(-100000, min(100000, y - h / 2))))
            p2 = (int(max(-100000, min(100000, x + w / 2))), int(max(-100000, min(100000, y + h / 2))))
            _draw_rect_bgr(out_bgr, p1, p2, (0, 165, 255), width=1)
        reason = "SELECT TARGET AGAIN" if health.get("requires_reselection") else health["reason"]
        text = f"TRACK GUARD: {status} {reason}"
        color_bgr = (0, 255, 0) if health.get("control_ready") else (0, 255, 255)
        if status in ("REJECTED", "LOST"):
            color_bgr = (0, 0, 255)
        _stamp_text_bgr(out_bgr, (40, max(10, height - 94)), text, color_bgr, size=16, cache=True)

    def _state_color_bgr(self, system_state):
        from lighttrack_control.domain.states import SystemState

        if system_state == SystemState.INITIALIZATION:
            return (0, 255, 255)
        if system_state == SystemState.FLIGHT:
            return (0, 255, 0)
        if system_state == SystemState.ENGAGE:
            return (0, 0, 255)
        return (255, 255, 255)

    def _paste_previews(self, out_bgr, state):
        if not isinstance(state, dict):
            return
        anchor = state.get("anchor_img")
        if anchor is None:
            return
        h_img, w_img = out_bgr.shape[:2]
        right_margin = 40
        top_margin = 40
        gap = 20

        anchor_bgr = _add_border_bgr(self._preview_bgr(anchor), border=2, color_bgr=(0, 255, 0))
        ah, aw = anchor_bgr.shape[:2]
        y_anchor = top_margin
        x_anchor = w_img - aw - right_margin
        if y_anchor + ah <= h_img and x_anchor >= 0:
            out_bgr[y_anchor : y_anchor + ah, x_anchor : x_anchor + aw] = anchor_bgr
            _stamp_text_bgr(out_bgr, (x_anchor, y_anchor + ah + 4), "Active Anchor", (0, 255, 0), size=12, cache=True)

        track_crop = state.get("track_crop")
        if track_crop is not None and aw > 4 and ah > 4:
            resized = self._preview_resize(self._preview_bgr(track_crop), (aw - 4, ah - 4))
            track_bgr = _add_border_bgr(resized, border=2, color_bgr=(0, 255, 0))
            th, tw = track_bgr.shape[:2]
            y_track = y_anchor + ah + gap
            x_track = w_img - tw - right_margin
            if y_track + th <= h_img and x_track >= 0:
                out_bgr[y_track : y_track + th, x_track : x_track + tw] = track_bgr
                _stamp_text_bgr(out_bgr, (x_track, y_track + th + 4), "Search Crop", (0, 255, 0), size=12, cache=True)

    def _draw_ekf_prediction(self, out_bgr, roll, estimator):
        from lighttrack_control.domain.geometry import roll_unleveled_pixel_offset

        yaw_pos, yaw_vel = estimator.kf_yaw.get_state()
        pitch_pos, pitch_vel = estimator.kf_pitch.get_state()
        dt_render = time.monotonic() - estimator.last_imu_time if estimator.last_imu_time else 0.0
        dt_render = min(max(dt_render, 0.0), 0.1)

        lambda_yaw_est = yaw_pos + yaw_vel * dt_render
        lambda_pitch_est = pitch_pos + pitch_vel * dt_render
        dx_frame, dy_frame = roll_unleveled_pixel_offset(
            lambda_yaw_est, lambda_pitch_est, estimator.cam_fx, estimator.cam_fy, roll
        )
        cx_pred = dx_frame + estimator.cam_cx
        cy_pred = dy_frame + estimator.cam_cy

        offsets = estimator.undistorted_box_offsets
        if offsets is not None:
            ideal_outline = offsets + np.array([cx_pred, cy_pred])
            raw_outline = estimator.camera_model.distort_pixels(ideal_outline)
            if np.all(np.isfinite(raw_outline)):
                clipped = np.rint(np.clip(raw_outline, -100000, 100000)).astype(int)
                pts = [tuple(point) for point in clipped]
                if len(pts) >= 2:
                    # Blue in BGR = (255, 0, 0) matching previous RGB (0, 0, 255)
                    for i in range(len(pts)):
                        _draw_segment_bgr(out_bgr, pts[i], pts[(i + 1) % len(pts)], (255, 0, 0), width=2)
        else:
            raw_point = estimator.camera_model.distort_pixels([[cx_pred, cy_pred]])[0]
            if np.all(np.isfinite(raw_point)):
                px, py = (int(round(max(-100000, min(100000, v)))) for v in raw_point)
                _draw_circle_outline_bgr(out_bgr, px, py, 4, (255, 0, 0), width=2)

    def _render_frame(self, event, roll, system_state, *, estimator, draw_ekf):
        img = event.frame
        if img is None:
            return
        arr = np.asarray(img)
        h, _w = arr.shape[:2]
        out_bgr = arr if arr.flags.writeable else arr.copy()

        state = event.state if isinstance(event.state, dict) else None
        if state is not None:
            vis_cx, vis_cy = state["target_pos"]
            cw, ch = state["target_sz"]
            p1 = (int(vis_cx - cw / 2), int(vis_cy - ch / 2))
            p2 = (int(vis_cx + cw / 2), int(vis_cy + ch / 2))
            # Red in BGR = (0, 0, 255) matching previous RGB (255, 0, 0)
            _draw_rect_bgr(out_bgr, p1, p2, (0, 0, 255), width=2)
            if draw_ekf:
                self._draw_ekf_prediction(out_bgr, roll, estimator)

        active_state = estimator.current_system_state if system_state is None else system_state
        state_color = (0, 255, 0)
        if active_state is not None:
            state_color = self._state_color_bgr(active_state)
            _stamp_text_bgr(out_bgr, (40, 32), f"SYS STATE: {active_state.name}", state_color, size=24, cache=True)

        self._paste_previews(out_bgr, state)

        if state is not None and "cls_score" in state:
            score = float(state["cls_score"])
            score_color = (0, 255, 0) if draw_ekf else state_color
            _stamp_text_bgr(out_bgr, (40, 72), f"{score:.2f}", score_color, size=24, cache=True)

        self._draw_thrust_mode(out_bgr, h)
        self._draw_logging_status(out_bgr, h, estimator)
        self._draw_tracker_guard(out_bgr, h, state)

        preview_kwargs = {}
        if state is not None:
            if "cls_score" in state:
                preview_kwargs["score"] = float(state["cls_score"])
            if "peak_separation" in state:
                preview_kwargs["peak_separation"] = float(state["peak_separation"])
            if "active_template_index" in state:
                preview_kwargs["active_template_index"] = int(state["active_template_index"])
            if "recovery_scan" in state:
                preview_kwargs["recovery_scan"] = bool(state["recovery_scan"])
        meta = getattr(event, "metadata", None)
        if isinstance(meta, dict):
            i0 = meta.get("inference_started_monotonic")
            i1 = meta.get("inference_finished_monotonic")
            if i0 is not None and i1 is not None and i1 >= i0:
                preview_kwargs["track_ms"] = (i1 - i0) * 1000.0

        estimator.streamer.push_to_pipeline(
            out_bgr,
            timestamp=event.timestamp,
            state_name=active_state.name if active_state is not None else None,
            tracking=estimator.is_tracking,
            **preview_kwargs,
        )

    def render(self, event, roll, system_state=None, *, estimator):
        """Render raw tracker box + diagnostics and push to the streamer."""
        self._render_frame(event, roll, system_state, estimator=estimator, draw_ekf=False)

    def render_ekf(self, event, roll, system_state=None, *, estimator):
        """Render raw tracker box + EKF predicted contour + diagnostics and push to streamer."""
        self._render_frame(event, roll, system_state, estimator=estimator, draw_ekf=True)

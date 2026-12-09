"""Self-contained LightTrack subwindow cropping utilities (RGA + Pillow/NumPy, no OpenCV)."""

import math
import numpy as np


def python2round(value):
    """Round half away from zero, matching legacy SiamFC/LightTrack crop indexing."""
    return int(math.floor(float(value) + 0.5))


def cxy_wh_2_rect(pos, sz):
    """Convert center (cx, cy) and size (w, h) to top-left [x, y, w, h]."""
    return np.array([pos[0] - sz[0] / 2.0, pos[1] - sz[1] / 2.0, sz[0], sz[1]], dtype=np.float64)


def get_axis_aligned_bbox(region):
    """Convert a 4-value or 8-value polygon region into center (cx, cy, w, h)."""
    region = np.asarray(region, dtype=np.float64).reshape(-1)
    if region.size == 8:
        cx = float(np.mean(region[0::2]))
        cy = float(np.mean(region[1::2]))
        x1 = float(np.min(region[0::2]))
        x2 = float(np.max(region[0::2]))
        y1 = float(np.min(region[1::2]))
        y2 = float(np.max(region[1::2]))
        area1 = np.linalg.norm(region[0:2] - region[2:4]) * np.linalg.norm(region[2:4] - region[4:6])
        area2 = (x2 - x1) * (y2 - y1)
        scale = math.sqrt(area1 / area2) if area2 > 0 else 1.0
        w = scale * (x2 - x1) + 1.0
        h = scale * (y2 - y1) + 1.0
        return cx, cy, w, h
    x, y, w, h = map(float, region[:4])
    return x + w / 2.0, y + h / 2.0, w, h


def _resize_patch(patch, model_sz, image_ops=None):
    target = (int(model_sz), int(model_sz))
    if patch.shape[0] == target[1] and patch.shape[1] == target[0]:
        return np.ascontiguousarray(patch)
    if image_ops is not None:
        return image_ops.resize(patch, target)
    from PIL import Image

    return np.asarray(Image.fromarray(patch).resize(target, Image.Resampling.BILINEAR)).copy()


def get_subwindow_tracking(
    im,
    pos,
    model_sz,
    original_sz,
    avg_chans,
    *,
    out_mode="no_torch",
    image_ops=None,
    return_mask=False,
    profiler=None,
    profile_prefix=None,
):
    """Extract a padded square subwindow around ``pos`` and resize to ``model_sz``."""
    del out_mode, return_mask, profiler, profile_prefix  # Kept for drop-in signature compatibility.
    sz = max(1, int(original_sz))
    im_h, im_w = im.shape[:2]
    channels = im.shape[2] if im.ndim == 3 else 1
    half = (sz + 1) / 2.0

    context_xmin = python2round(float(pos[0]) - half)
    context_xmax = context_xmin + sz - 1
    context_ymin = python2round(float(pos[1]) - half)
    context_ymax = context_ymin + sz - 1

    left_pad = int(max(0, -context_xmin))
    top_pad = int(max(0, -context_ymin))
    right_pad = int(max(0, context_xmax - im_w + 1))
    bottom_pad = int(max(0, context_ymax - im_h + 1))

    src_x0 = max(0, context_xmin)
    src_x1 = min(im_w, context_xmax + 1)
    src_y0 = max(0, context_ymin)
    src_y1 = min(im_h, context_ymax + 1)

    if any((top_pad, bottom_pad, left_pad, right_pad)):
        fill = np.asarray(avg_chans, dtype=np.float32)
        if np.issubdtype(im.dtype, np.integer):
            fill = np.clip(np.rint(fill), 0, 255).astype(im.dtype)
        else:
            fill = fill.astype(im.dtype)
        # Allocate only the sz x sz target patch instead of padding the entire frame.
        patch = np.empty((sz, sz, channels), dtype=im.dtype)
        patch[:, :, :] = fill
        if src_x1 > src_x0 and src_y1 > src_y0:
            dst_x0 = src_x0 - context_xmin
            dst_y0 = src_y0 - context_ymin
            patch[
                dst_y0 : dst_y0 + (src_y1 - src_y0),
                dst_x0 : dst_x0 + (src_x1 - src_x0),
                :,
            ] = im[src_y0:src_y1, src_x0:src_x1, :]
    else:
        patch = im[src_y0:src_y1, src_x0:src_x1, :]

    if patch.size == 0:
        fill = np.asarray(avg_chans, dtype=np.float32)
        if np.issubdtype(im.dtype, np.integer):
            fill = np.clip(np.rint(fill), 0, 255).astype(im.dtype)
        patch = np.broadcast_to(fill, (int(model_sz), int(model_sz), channels)).copy()
    else:
        patch = _resize_patch(np.ascontiguousarray(patch), model_sz, image_ops=image_ops)

    crop_info = {
        "crop_cords": (context_xmin, context_xmax, context_ymin, context_ymax),
        "pad_info": (top_pad, left_pad, im_h, im_w),
    }
    return patch, crop_info

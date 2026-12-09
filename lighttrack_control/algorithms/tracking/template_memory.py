"""Immutable Init anchor + slow EMA template memory with cosine similarity gate."""

import math


def _flatten_floats(values):
    if hasattr(values, "ravel"):
        return values.ravel().tolist()
    if isinstance(values, (list, tuple)):
        out = []
        for item in values:
            out.extend(_flatten_floats(item))
        return out
    return [float(values)]


def _object_interior(arr):
    """Focus 4D NHWC exemplar tensors (1, H, W, C) on the central object region.

    LightTrack crops ``z_crop`` with ``context_amount = 0.5``, so ~75% of the
    8x8 feature map belongs to surrounding background. Slicing the central half
    (e.g. ``2:6, 2:6`` for 8x8) preserves target identity across background changes.
    """
    if arr.ndim == 4 and arr.shape[1] >= 6 and arr.shape[2] >= 6:
        mh = arr.shape[1] // 4
        mw = arr.shape[2] // 4
        return arr[:, mh : arr.shape[1] - mh, mw : arr.shape[2] - mw, :]
    return arr


def template_cosine_similarity(a, b):
    """Cosine similarity of two Init RKNN feature tensors (returns -1.0 on invalid input)."""
    try:
        import numpy as np
    except ImportError:
        np = None

    if np is not None:
        raw_a = np.asarray(a, dtype=np.float64)
        raw_b = np.asarray(b, dtype=np.float64)
        if raw_a.shape == raw_b.shape:
            raw_a = _object_interior(raw_a)
            raw_b = _object_interior(raw_b)
        arr_a = raw_a.ravel()
        arr_b = raw_b.ravel()
        if arr_a.size == 0 or arr_a.size != arr_b.size:
            return -1.0
        if not (np.isfinite(arr_a).all() and np.isfinite(arr_b).all()):
            return -1.0
        aa = float(np.dot(arr_a, arr_a))
        bb = float(np.dot(arr_b, arr_b))
        if aa < 1e-12 or bb < 1e-12:
            return -1.0
        return float(np.dot(arr_a, arr_b) / math.sqrt(aa * bb))

    va = _flatten_floats(a)
    vb = _flatten_floats(b)
    if not va or len(va) != len(vb):
        return -1.0
    dot = aa = bb = 0.0
    for xa, xb in zip(va, vb):
        if not (math.isfinite(xa) and math.isfinite(xb)):
            return -1.0
        dot += xa * xb
        aa += xa * xa
        bb += xb * xb
    if aa < 1e-12 or bb < 1e-12:
        return -1.0
    return float(dot / math.sqrt(aa * bb))


def admit_trusted_template(anchor_sim, nearest_sim, *, min_anchor_sim=0.25, max_nearest_sim=0.995):
    """Accept observations moderately similar to the immutable anchor and non-duplicate."""
    return (
        math.isfinite(anchor_sim)
        and math.isfinite(nearest_sim)
        and anchor_sim >= min_anchor_sim
        and nearest_sim < max_nearest_sim
    )


def update_template_ema(adaptive, observation, alpha=0.05):
    """Update auxiliary EMA feature tensor without mutating the immutable anchor."""
    if not math.isfinite(alpha) or not (0.0 < alpha <= 1.0):
        return None
    try:
        import numpy as np
    except ImportError:
        np = None

    if np is not None:
        obs = np.asarray(observation, dtype=np.float32)
        if obs.size == 0 or not np.isfinite(obs).all():
            return None
        if adaptive is None:
            return obs.copy()
        cur = np.asarray(adaptive, dtype=np.float32)
        if cur.shape != obs.shape or not np.isfinite(cur).all():
            return None
        return (cur + np.float32(alpha) * (obs - cur)).astype(obs.dtype, copy=False)

    obs_list = _flatten_floats(observation)
    if not obs_list or not all(math.isfinite(v) for v in obs_list):
        return None
    if adaptive is None:
        return list(obs_list)
    cur_list = _flatten_floats(adaptive)
    if len(cur_list) != len(obs_list) or not all(math.isfinite(v) for v in cur_list):
        return None
    return [c + alpha * (o - c) for c, o in zip(cur_list, obs_list)]


class TemplateMemory:
    """Maintains an immutable Init anchor alongside one optional slow-EMA adaptive feature."""

    def __init__(
        self,
        *,
        ema_alpha=0.05,
        min_stable_streak=30,
        min_update_interval=90,
        min_anchor_similarity=0.40,
        admit_anchor_similarity=0.25,
    ):
        self.ema_alpha = float(ema_alpha)
        self.min_stable_streak = int(min_stable_streak)
        self.min_update_interval = int(min_update_interval)
        self.min_anchor_similarity = float(min_anchor_similarity)
        self.admit_anchor_similarity = float(admit_anchor_similarity)

        self.anchor = None
        self.adaptive = None
        self.stable_streak = 0
        self.last_update_frame = -10**9
        self.active_index = 0
        self.local_anchor_fallback = False

    def reset(self, anchor_feature):
        self.anchor = anchor_feature.copy() if hasattr(anchor_feature, "copy") else anchor_feature
        self.adaptive = None
        self.stable_streak = 0
        self.last_update_frame = -10**9
        self.active_index = 0
        self.local_anchor_fallback = False

    @property
    def adapted_count(self):
        return 1 if self.adaptive is not None else 0

    def get_feature(self, index=None):
        idx = self.active_index if index is None else index
        if idx == 1 and self.adaptive is not None:
            return self.adaptive
        return self.anchor

    def should_capture(self, frame_index, stable):
        if not stable:
            self.stable_streak = 0
            return False
        self.stable_streak += 1
        return (
            self.stable_streak >= self.min_stable_streak
            and (frame_index - self.last_update_frame) >= self.min_update_interval
        )

    def try_update_adaptive(self, candidate_feature, frame_index):
        """Gate a candidate Init feature against immutable anchor before applying EMA."""
        if self.anchor is None:
            return False, -1.0
        anchor_sim = template_cosine_similarity(self.anchor, candidate_feature)
        nearest_sim = (
            max(anchor_sim, template_cosine_similarity(self.adaptive, candidate_feature))
            if self.adaptive is not None
            else anchor_sim
        )
        if not admit_trusted_template(
            anchor_sim, nearest_sim, min_anchor_sim=self.admit_anchor_similarity
        ):
            return False, anchor_sim
        updated = update_template_ema(self.adaptive, candidate_feature, alpha=self.ema_alpha)
        if updated is None:
            return False, anchor_sim
        self.adaptive = updated
        self.last_update_frame = int(frame_index)
        self.stable_streak = 0
        return True, anchor_sim

    def verify_recovery_candidate(self, candidate_feature):
        """Compare a recovery candidate's Init feature against the immutable Init anchor."""
        if self.anchor is None:
            return False, -1.0
        sim = template_cosine_similarity(self.anchor, candidate_feature)
        return sim >= self.min_anchor_similarity, sim

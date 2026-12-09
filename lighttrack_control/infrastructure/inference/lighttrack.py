"""Production LightTrack RKNN tracker (RK3588 & RK3576, zero OpenCV, strict validation)."""

from collections import deque
from contextlib import AbstractContextManager
from enum import Enum
import logging
import math
import numpy as np

from lighttrack_control.algorithms.tracking.box_filter import BoxFilter
from lighttrack_control.algorithms.tracking.crop import (
    cxy_wh_2_rect,
    get_subwindow_tracking,
    python2round,
)
from lighttrack_control.algorithms.tracking.recovery_policy import (
    compute_peak_separation,
    local_recovery_tile,
    recovery_anchor_revisit,
    recovery_anchor_tile,
    recovery_template_index,
    same_recovery_candidate,
    scale_aware_recovery_tile,
    scale_needs_confirmation,
)
from lighttrack_control.algorithms.tracking.template_memory import TemplateMemory
from lighttrack_control.config import TrackerPolicyConfig
from lighttrack_control.infrastructure.inference.rknn_runtime import RknnModel
from lighttrack_control.infrastructure.profiling import get_profiler, profile_span, profiled

logger = logging.getLogger(__name__)


class TrackerStatus(Enum):
    TRACKING = "TRACKING"
    UNCERTAIN = "UNCERTAIN"
    LOST = "LOST"


def calculate_rmsd(tracking_history):
    """Calculate position and size RMSD over recent tracked box dictionaries."""
    if len(tracking_history) < 2:
        return 0.0, 0.0
    position_deltas = [
        math.hypot(
            tracking_history[i]["x"] - tracking_history[i - 1]["x"],
            tracking_history[i]["y"] - tracking_history[i - 1]["y"],
        )
        for i in range(1, len(tracking_history))
    ]
    size_deltas = [
        math.hypot(
            tracking_history[i]["width"] - tracking_history[i - 1]["width"],
            tracking_history[i]["height"] - tracking_history[i - 1]["height"],
        )
        for i in range(1, len(tracking_history))
    ]
    return (
        float(np.sqrt(np.mean(np.square(position_deltas)))),
        float(np.sqrt(np.mean(np.square(size_deltas)))),
    )


class LightTrackConfig:
    """Hyper-parameters for LightTrack template/search inference."""

    def __init__(self, stride=16, even=0, exemplar_size=0):
        self.penalty_k = 0.22
        self.window_influence = 0.38
        self.lr = 0.18
        self.windowing = "cosine"
        if even:
            self.exemplar_size = 128
            self.instance_size = 256
        else:
            self.exemplar_size = 127
            self.instance_size = 255
        if int(exemplar_size) > 0:
            self.exemplar_size = int(exemplar_size)
        self.total_stride = stride
        self.score_size = int(round(self.instance_size / self.total_stride))
        self.context_amount = 0.5
        self.ratio = 0.94
        self.detection_threshold = 0.6

    def update(self, newparam=None):
        if newparam:
            for key, value in newparam.items():
                setattr(self, key, value)
            self.renew()

    def renew(self):
        self.score_size = int(round(self.instance_size / self.total_stride))


# Backwards-compatible alias
Config = LightTrackConfig


class Lighttrack(AbstractContextManager):
    """Siamese LightTrack tracker with configurable NPU core masks (RK3588 / RK3576)."""

    CONFIDENCE_LOST_THRESHOLD = 0.69
    LOST_MISS_THRESHOLD = 5

    def __init__(
        self,
        model_z_path,
        model_x_path,
        bus=None,
        even=0,
        exemplar_size=0,
        model_expects_rgb=False,
        model_expects_uint8=False,
        camera_model=None,
        image_ops=None,
        *,
        z_core_mask="NPU_CORE_1",
        x_core_mask="NPU_CORE_0",
        emit_debug_crops=False,
        z_model=None,
        x_model=None,
        runtime_factory=None,
        policy=None,
    ):
        self.image_ops = image_ops
        self.camera_model = camera_model
        self.emit_debug_crops = bool(emit_debug_crops)
        self.policy = policy if policy is not None else TrackerPolicyConfig()
        self.box_guard = None
        if camera_model is None:
            logger.warning("No camera calibration supplied; tracker rotation compensation disabled")

        self.z_model = z_model
        self.x_model = x_model
        try:
            if self.z_model is None:
                self.z_model = RknnModel(
                    model_z_path,
                    core_mask=z_core_mask,
                    runtime_factory=runtime_factory,
                    name="lighttrack_z",
                )
            if self.x_model is None:
                self.x_model = RknnModel(
                    model_x_path,
                    core_mask=x_core_mask,
                    runtime_factory=runtime_factory,
                    name="lighttrack_x",
                )
        except Exception:
            self.close()
            raise

        self.stride = 16
        self.even = even
        self.exemplar_size = int(exemplar_size)
        self.model_expects_rgb = bool(model_expects_rgb)
        self.model_expects_uint8 = bool(model_expects_uint8)
        self.kalman_observations = []
        self.kalman_tracked_objects = []
        self.track_id = 0
        self.sigma_proc = 100.0
        self.sigma_meas = 2.0
        self.tracking_history = deque(maxlen=30)
        self.rmsd_position_history = deque(maxlen=30)
        self.rmsd_size_history = deque(maxlen=30)
        self.prev_target_sz = None
        self.last_timestamp = None
        self.bus = bus
        self.im_for_train = None
        self.detected_boxes = []
        self.avg_chans = np.zeros(3, dtype=np.float32)
        self.input_w = 0
        self.input_h = 0
        self.z_state = None
        self.grid_to_search_x = None
        self.grid_to_search_y = None
        self.status = TrackerStatus.LOST
        self._low_conf_streak = 0
        self._closed = False
        self._cls_outputs_are_logits = False
        self._input_is_bgr = False

        # RV1106-ported tracker policies (independently toggleable via self.policy)
        self.box_filter = BoxFilter()
        self.template_memory = TemplateMemory(
            ema_alpha=self.policy.template_ema_alpha,
            min_stable_streak=self.policy.template_stable_streak,
            min_update_interval=self.policy.template_update_interval,
            min_anchor_similarity=self.policy.recovery_min_anchor_similarity,
        )
        self._frame_counter = 0
        self._lost_since = None
        self._recovery_attempt = 0
        self._recovery_tile_index = 0
        self._recovery_anchor = None
        self._pending_valid = False
        self._pending_hits = 0
        self._pending_box = None
        self._pending_template_idx = 0
        self._pending_recovery_side = 0
        self._init_aspect = None

    def _clear_pending(self):
        self._pending_valid = False
        self._pending_hits = 0
        self._pending_box = None
        self._pending_template_idx = 0
        self._pending_recovery_side = 0
        self._init_aspect = None

    def close(self):
        if self._closed:
            return
        self._closed = True
        for attr in ("z_model", "x_model"):
            model = getattr(self, attr, None)
            if model is not None:
                try:
                    model.release()
                except Exception:
                    logger.warning("Failed to release %s", attr, exc_info=True)

    def release(self):
        self.close()

    def __exit__(self, exc_type, exc, traceback):
        self.close()
        return False

    @profiled("tracker.normalize")
    def normalize(self, img, *, is_bgr=False):
        """Match the exact channel ordering (BGR or RGB) expected by the RKNN models."""
        need_swap = bool(is_bgr) if self.model_expects_rgb else (not bool(is_bgr))
        if need_swap:
            img = np.ascontiguousarray(img[..., ::-1])
        else:
            img = np.ascontiguousarray(img)
        return np.expand_dims(img, 0)

    def _run_template_model(self, z_crop, *, is_bgr=False):
        tensor = self.normalize(z_crop, is_bgr=is_bgr)
        tensor = tensor.astype(np.uint8) if self.model_expects_uint8 else tensor.astype(np.float32)
        outputs = self.z_model.inference(inputs=[tensor], expected_count=1)
        z_state = outputs[0]
        if z_state.ndim == 4:
            z_state = np.transpose(z_state, (0, 2, 3, 1))
        return np.ascontiguousarray(z_state)

    @profiled("tracker.template_init")
    def init(self, im, target_pos, target_sz, timestamp, *, input_is_bgr=False):
        state = {}
        self._input_is_bgr = bool(input_is_bgr)
        self.last_timestamp = timestamp
        target_pos = np.asarray(target_pos, dtype=np.float64).copy()
        target_sz = np.asarray(target_sz, dtype=np.float64).copy()
        self.prev_target_sz = target_sz.copy()
        self._init_aspect = max(1e-3, float(target_sz[0]) / max(1.0, float(target_sz[1])))

        self.im_for_train = None
        self.tracking_history.clear()
        self.rmsd_position_history.clear()
        self.rmsd_size_history.clear()
        self.kalman_tracked_objects.clear()
        self.kalman_observations.clear()
        self.detected_boxes = []
        self.status = TrackerStatus.TRACKING
        self._low_conf_streak = 0
        self._frame_counter = 0
        self._lost_since = None
        self._recovery_attempt = 0
        self._recovery_tile_index = 0
        self._clear_pending()

        p = LightTrackConfig(stride=self.stride, even=self.even, exemplar_size=self.exemplar_size)
        h, w = im.shape[:2]
        state["im_h"] = h
        state["im_w"] = w
        self.input_w = w
        self.input_h = h
        if self.box_guard is not None:
            self.box_guard.reset(target_pos, target_sz, timestamp, w, h)

        p.renew()
        self.grids(p)

        wc_z = target_sz[0] + p.context_amount * float(np.sum(target_sz))
        hc_z = target_sz[1] + p.context_amount * float(np.sum(target_sz))
        s_z = max(1, round(math.sqrt(max(1.0, wc_z * hc_z))))

        self.avg_chans = np.mean(im[::8, ::8], axis=(0, 1))
        z_crop, crop_info = get_subwindow_tracking(
            im,
            target_pos,
            p.exemplar_size,
            s_z,
            self.avg_chans,
            out_mode="no_torch",
            image_ops=self.image_ops,
            return_mask=False,
            profiler=get_profiler(self),
            profile_prefix="tracker.template_crop",
        )
        location = cxy_wh_2_rect(target_pos, target_sz)
        roi = (location[0], location[1], location[0] + location[2], location[1] + location[3])
        z_crop, _ = self.draw_bounding_box_on_patch(
            im_patch=z_crop,
            roi=roi,
            crop_info=crop_info,
            model_sz=p.exemplar_size,
            original_sz=s_z,
        )

        with profile_span(self, "tracker.template_rknn"):
            z_state = self._run_template_model(z_crop, is_bgr=self._input_is_bgr)

        if p.windowing == "cosine":
            window = np.outer(np.hanning(p.score_size), np.hanning(p.score_size))
        elif p.windowing == "uniform":
            window = np.ones((int(p.score_size), int(p.score_size)), dtype=np.float64)
        else:
            raise ValueError(f"Unsupported window type: {p.windowing!r}")

        state["p"] = p
        state["window"] = window
        state["target_pos"] = target_pos
        state["target_sz"] = target_sz
        state["neural_target_pos"] = target_pos.copy()
        state["neural_target_sz"] = target_sz.copy()
        state["egomotion_offset"] = (0.0, 0.0)
        state["cls_score"] = 1.0
        state["tracker_status"] = self.status.value
        state["z_state"] = z_state
        state["kalman_boxes"] = self.kalman_tracked_objects
        state["peak_separation"] = 1.0
        state["alternative_peak"] = 0.0
        state["recovery_scan"] = False
        state["active_template_index"] = 0
        state["anchor_similarity"] = 1.0
        if self.emit_debug_crops:
            state["anchor_img"] = z_crop.copy()
        self.z_state = z_state
        self.template_memory.reset(z_state)
        self.box_filter.reset(target_pos[0], target_pos[1], target_sz[0], target_sz[1])
        self._recovery_anchor = (
            float(target_pos[0]),
            float(target_pos[1]),
            float(target_sz[0]),
            float(target_sz[1]),
        )
        return state

    def _extract_template_feature(self, im, target_pos, target_sz, p=None):
        """Extract an exemplar feature tensor without mutating the immutable Init anchor."""
        cfg = p if p is not None else LightTrackConfig(stride=self.stride, even=self.even, exemplar_size=self.exemplar_size)
        wc_z = float(target_sz[0]) + cfg.context_amount * float(target_sz[0] + target_sz[1])
        hc_z = float(target_sz[1]) + cfg.context_amount * float(target_sz[0] + target_sz[1])
        s_z = max(1, round(math.sqrt(max(1.0, wc_z * hc_z))))
        z_crop, _ = get_subwindow_tracking(
            im,
            target_pos,
            cfg.exemplar_size,
            s_z,
            self.avg_chans,
            out_mode="no_torch",
            image_ops=self.image_ops,
            return_mask=False,
            profiler=get_profiler(self),
            profile_prefix="tracker.template_crop",
        )
        with profile_span(self, "tracker.template_rknn"):
            z_feat = self._run_template_model(z_crop, is_bgr=self._input_is_bgr)
        return z_feat, z_crop

    @profiled("tracker.template_refresh")
    def update_z_state(self, im, target_pos, target_sz, state=None):
        """Refresh the template feature tensor (transposed and persisted to state['z_state'])."""
        p = LightTrackConfig(stride=self.stride, even=self.even, exemplar_size=self.exemplar_size)
        p.renew()
        self.grids(p)
        self.avg_chans = np.mean(im[::8, ::8], axis=(0, 1))
        z_state, z_crop = self._extract_template_feature(im, target_pos, target_sz, p=p)
        self.z_state = z_state
        if state is not None:
            state["z_state"] = z_state
        return z_crop.copy() if self.emit_debug_crops else None

    @staticmethod
    def sigmoid(z):
        clipped = np.clip(np.asarray(z, dtype=np.float64), -60.0, 60.0)
        return 1.0 / (1.0 + np.exp(-clipped))

    def _decode_cls_scores(self, cls_raw):
        """Decode cls head to [0, 1] probabilities without double-sigmoiding pre-activated RKNN models."""
        arr = np.asarray(cls_raw, dtype=np.float64)
        while arr.ndim > 2:
            arr = arr[0]
        if not self._cls_outputs_are_logits:
            if float(np.min(arr)) < -0.05 or float(np.max(arr)) > 1.05:
                self._cls_outputs_are_logits = True
        if self._cls_outputs_are_logits:
            return self.sigmoid(arr)
        return np.clip(arr, 0.0, 1.0)

    def get_all_detected_boxes(self):
        return list(self.detected_boxes) if self.detected_boxes is not None else []

    def update(
        self,
        x_crops,
        target_pos,
        target_sz,
        window,
        scale_z,
        p,
        state,
        debug=False,
        *,
        window_influence_override=None,
        disable_spatial_penalty=False,
        template_feature=None,
    ):
        with profile_span(self, "tracker.search_input"):
            z_feat = state["z_state"] if template_feature is None else template_feature
            x_tensor = x_crops.astype(np.uint8) if self.model_expects_uint8 else x_crops.astype(np.float32)
            search_inputs = [z_feat, x_tensor]
        with profile_span(self, "tracker.search_rknn"):
            outputs = self.x_model.inference(inputs=search_inputs, expected_count=2)

        with profile_span(self, "tracker.search_postprocess"):
            cls_raw = outputs[0]
            bbox_raw = outputs[1]
            cls_score = self._decode_cls_scores(cls_raw)
            bbox_pred = bbox_raw[0] if bbox_raw.ndim == 4 else bbox_raw
            if cls_score.shape != self.grid_to_search_x.shape:
                raise RuntimeError(
                    f"LightTrack cls_score shape {cls_score.shape} != grid shape {self.grid_to_search_x.shape}"
                )
            if bbox_pred.shape != (4, *cls_score.shape):
                raise RuntimeError(
                    f"LightTrack bbox_pred shape {bbox_pred.shape} != expected {(4, *cls_score.shape)}"
                )

            pred_x1 = self.grid_to_search_x - bbox_pred[0]
            pred_y1 = self.grid_to_search_y - bbox_pred[1]
            pred_x2 = self.grid_to_search_x + bbox_pred[2]
            pred_y2 = self.grid_to_search_y + bbox_pred[3]

            pred_w_map = np.maximum(pred_x2 - pred_x1, 1e-6)
            pred_h_map = np.maximum(pred_y2 - pred_y1, 1e-6)
            safe_sz_w = max(float(target_sz[0]), 1e-6)
            safe_sz_h = max(float(target_sz[1]), 1e-6)

            s_c = self.change(
                self.sz(pred_w_map, pred_h_map) / max(float(self.sz_wh((safe_sz_w, safe_sz_h))), 1e-6)
            )
            r_c = self.change((safe_sz_w / safe_sz_h) / (pred_w_map / pred_h_map))

            penalty = np.exp(-(r_c * s_c - 1.0) * p.penalty_k)
            win_influence = (
                p.window_influence
                if window_influence_override is None
                else float(window_influence_override)
            )
            pscore = penalty * cls_score
            pscore = pscore * (1.0 - win_influence) + window * win_influence

            # Both dist_grid_global and max_allowed_jump are in original frame pixels.
            safe_scale_z = max(float(scale_z), 1e-6)
            unscaled_sz = np.asarray(target_sz, dtype=np.float64) / safe_scale_z
            center_px = p.instance_size // 2
            max_allowed_jump = max(float(np.max(unscaled_sz)) * 1.25, 1e-6)
            if not disable_spatial_penalty:
                dist_grid_px = np.hypot(
                    self.grid_to_search_x - center_px,
                    self.grid_to_search_y - center_px,
                )
                dist_grid_global = dist_grid_px / safe_scale_z
                spatial_penalty = np.exp(-0.5 * (dist_grid_global / max_allowed_jump) ** 2)
                pscore = pscore * spatial_penalty

            r_max, c_max = np.unravel_index(int(np.argmax(pscore)), pscore.shape)
            max_pscore = float(pscore[r_max, c_max])

            # Compute peak separation on raw sigmoid cls_score excluding the target's own footprint
            # in the 16x16 map so large/wide targets do not self-reject their own score plateau.
            stride = max(1.0, float(p.total_stride))
            excl_c = max(3, min(6, int(math.ceil(0.5 * safe_sz_w / stride)) + 1))
            excl_r = max(3, min(6, int(math.ceil(0.5 * safe_sz_h / stride)) + 1))
            peak_sep, alt_peak, _ = compute_peak_separation(
                cls_score,
                int(r_max),
                int(c_max),
                exclude_radius_r=excl_r,
                exclude_radius_c=excl_c,
            )
            state["peak_separation"] = float(peak_sep)
            state["alternative_peak"] = float(alt_peak)
            state["_bg_median"] = float(np.median(cls_score))
            peak_dist_crop = math.hypot(
                float(self.grid_to_search_x[r_max, c_max]) - center_px,
                float(self.grid_to_search_y[r_max, c_max]) - center_px,
            )
            state["_peak_centered"] = peak_dist_crop <= (max(safe_sz_w, safe_sz_h) * 0.65 + 32.0)

            detected_boxes = []
            for i, j in np.argwhere(pscore > p.detection_threshold):
                box_xs = 0.5 * (pred_x1[i, j] + pred_x2[i, j])
                box_ys = 0.5 * (pred_y1[i, j] + pred_y2[i, j])
                box_w = pred_x2[i, j] - pred_x1[i, j]
                box_h = pred_y2[i, j] - pred_y1[i, j]
                d_xs = (box_xs - center_px) / safe_scale_z
                d_ys = (box_ys - center_px) / safe_scale_z
                cand_pos = np.array([target_pos[0] + d_xs, target_pos[1] + d_ys], dtype=np.float64)
                cand_sz = np.array([box_w / safe_scale_z, box_h / safe_scale_z], dtype=np.float64)
                if disable_spatial_penalty or np.linalg.norm(cand_pos - target_pos) <= max_allowed_jump:
                    detected_boxes.append((cand_pos, cand_sz, float(pscore[i, j])))
            self.detected_boxes = detected_boxes

            best_x1 = float(pred_x1[r_max, c_max])
            best_y1 = float(pred_y1[r_max, c_max])
            best_x2 = float(pred_x2[r_max, c_max])
            best_y2 = float(pred_y2[r_max, c_max])

            pred_xs = 0.5 * (best_x1 + best_x2)
            pred_ys = 0.5 * (best_y1 + best_y2)
            pred_w = (best_x2 - best_x1) / safe_scale_z
            pred_h = (best_y2 - best_y1) / safe_scale_z
            diff_xs = (pred_xs - center_px) / safe_scale_z
            diff_ys = (pred_ys - center_px) / safe_scale_z

            best_cls = float(cls_score[r_max, c_max])
            lr = float(penalty[r_max, c_max]) * best_cls * p.lr

            # Guard against single-frame bbox_pred inflation before smoothing.
            clamped_pred_w = float(np.clip(pred_w, unscaled_sz[0] * 0.80, unscaled_sz[0] * 1.25))
            clamped_pred_h = float(np.clip(pred_h, unscaled_sz[1] * 0.80, unscaled_sz[1] * 1.25))

            res_pos = np.array([target_pos[0] + diff_xs, target_pos[1] + diff_ys], dtype=np.float64)
            res_w = clamped_pred_w * lr + (1.0 - lr) * unscaled_sz[0]
            res_h = clamped_pred_h * lr + (1.0 - lr) * unscaled_sz[1]
            # Preserve true geometric scale while preventing aspect-ratio inflation onto arms/clutter.
            if self._init_aspect is not None and res_w > 1.0 and res_h > 1.0:
                min_ar = self._init_aspect * 0.65
                max_ar = self._init_aspect * 1.55
                cur_ar = res_w / res_h
                if cur_ar < min_ar or cur_ar > max_ar:
                    clamped_ar = max(min_ar, min(max_ar, cur_ar))
                    area = res_w * res_h
                    res_w = math.sqrt(area * clamped_ar)
                    res_h = math.sqrt(area / clamped_ar)
            res_sz = np.array([res_w, res_h], dtype=np.float64)

            if debug:
                return res_pos, res_sz, max_pscore, best_cls, cls_score
            return res_pos, res_sz, max_pscore, best_cls

    @profiled("tracker.crop_preview")
    def draw_bounding_box_on_patch(self, im_patch, roi, crop_info, model_sz, original_sz):
        context_xmin, _, context_ymin, _ = crop_info["crop_cords"]
        roi_xmin, roi_ymin, roi_xmax, roi_ymax = roi
        scale = model_sz / max(float(original_sz), 1e-6)
        new_xmin = int((roi_xmin - context_xmin) * scale)
        new_ymin = int((roi_ymin - context_ymin) * scale)
        new_xmax = int((roi_xmax - context_xmin) * scale)
        new_ymax = int((roi_ymax - context_ymin) * scale)
        return im_patch.copy(), ((new_xmin, new_ymin), (new_xmax, new_ymax))

    def set_kalmar_q_r(self, new_q, new_r):
        self.sigma_proc = float(new_q)
        self.sigma_meas = float(new_r)

    def add_track(self, tracked_objects, observation, dt=1.0 / 30.0):
        from lighttrack_control.algorithms.tracking.tracked_box import TrackedBox

        x, y, w, h = observation
        tp = TrackedBox([x, 0, y, 0, w, 0, h, 0], self.sigma_proc, self.sigma_meas, dt=dt)
        tp.boundary.xmin, tp.boundary.ymin = 0, 0
        tp.boundary.xmax, tp.boundary.ymax = self.input_w, self.input_h
        tp.id = self.track_id
        self.track_id += 1
        tracked_objects.append(tp)

    def calculate_egomotion_offset_3axis(self, target_pos, prev_att, current_att, img_w, img_h):
        if self.camera_model is None:
            return 0.0, 0.0
        if (img_w, img_h) != (self.camera_model.width, self.camera_model.height):
            raise ValueError("Tracker frame dimensions do not match camera calibration")
        return self.camera_model.rotational_offset(target_pos, prev_att, current_att)

    def _select_search_window(self, p, im_w, im_h, target_pos, target_sz, dt, timestamp):
        """Choose search crop center/size, recovery flag, and template index."""
        allow_recovery = (
            self.status == TrackerStatus.LOST
            and self.policy.spiral_recovery_enabled
            and (self.box_guard is None or self.box_guard.guard.lost_reason is None)
        )
        if allow_recovery:
            if self._lost_since is None:
                self._lost_since = 0.0 if timestamp is None else float(timestamp)
            lost_elapsed = (
                0.0 if (timestamp is None or self._lost_since is None) else max(0.0, float(timestamp) - self._lost_since)
            )
            ax, ay, aw, ah = self._recovery_anchor or (
                float(target_pos[0]),
                float(target_pos[1]),
                float(target_sz[0]),
                float(target_sz[1]),
            )
            if self._pending_valid and self._pending_box is not None:
                px, py, pw, ph = self._pending_box
                return (
                    np.array([px, py], dtype=np.float64),
                    np.array([pw, ph], dtype=np.float64),
                    int(self._pending_recovery_side),
                    True,
                    int(self._pending_template_idx),
                )
            if lost_elapsed < self.policy.local_recovery_s:
                tile = local_recovery_tile(
                    im_w,
                    im_h,
                    aw,
                    ah,
                    self._recovery_tile_index,
                    update_side=p.instance_size,
                    exemplar_side=p.exemplar_size,
                    anchor_x=ax,
                    anchor_y=ay,
                )
            elif recovery_anchor_revisit(self._recovery_attempt):
                tile = recovery_anchor_tile(
                    im_w,
                    im_h,
                    aw,
                    ah,
                    update_side=p.instance_size,
                    exemplar_side=p.exemplar_size,
                    origin_x=ax,
                    origin_y=ay,
                )
            else:
                tile = scale_aware_recovery_tile(
                    im_w,
                    im_h,
                    aw,
                    ah,
                    self._recovery_tile_index,
                    update_side=p.instance_size,
                    exemplar_side=p.exemplar_size,
                    origin_x=ax,
                    origin_y=ay,
                )
            if self.policy.template_memory_enabled and not self.template_memory.local_anchor_fallback:
                tpl_idx = recovery_template_index(
                    self._recovery_tile_index,
                    tile.tile_count,
                    self.template_memory.adapted_count,
                )
            else:
                tpl_idx = 0
            self._recovery_attempt += 1
            self._recovery_tile_index += 1
            return (
                np.array([tile.center_x, tile.center_y], dtype=np.float64),
                np.array([aw, ah], dtype=np.float64),
                int(tile.side),
                True,
                int(tpl_idx),
            )

        if (
            self.policy.log_box_filter_enabled
            and self.box_guard is None
            and self.box_filter.initialized
            and self.status == TrackerStatus.TRACKING
        ):
            pred = self.box_filter.predict(dt)
            search_pos = np.array(
                [max(0.0, min(float(im_w), pred.x)), max(0.0, min(float(im_h), pred.y))],
                dtype=np.float64,
            )
            search_sz = np.array(
                [max(4.0, min(float(im_w), pred.width)), max(4.0, min(float(im_h), pred.height))],
                dtype=np.float64,
            )
        else:
            search_pos = target_pos.copy()
            search_sz = target_sz.copy()

        tpl_idx = 0
        if (
            self.policy.template_memory_enabled
            and self.template_memory.adaptive is not None
            and not self.template_memory.local_anchor_fallback
        ):
            tpl_idx = 1
        return search_pos, search_sz, 0, False, tpl_idx

    def _maybe_update_adaptive_template(self, im, target_pos, target_sz, pre_pos, pre_sz, best_cls, ambiguous_peak, p, state):
        """Update slow EMA auxiliary template on verified stable frames without mutating Init anchor."""
        if not self.policy.template_memory_enabled or self.template_memory.anchor is None:
            return
        disp = math.hypot(float(target_pos[0]) - float(pre_pos[0]), float(target_pos[1]) - float(pre_pos[1]))
        diag = max(1.0, math.hypot(float(target_sz[0]), float(target_sz[1])))
        scale_stable = not scale_needs_confirmation(
            float(target_sz[0]),
            float(target_sz[1]),
            float(pre_sz[0]),
            float(pre_sz[1]),
            self.policy.scale_jump_ratio,
        )
        aspect_stable = True
        if self._init_aspect is not None and float(target_sz[1]) > 1.0:
            cur_ar = float(target_sz[0]) / float(target_sz[1])
            aspect_stable = (0.85 * self._init_aspect) <= cur_ar <= (1.18 * self._init_aspect)
        stable = (float(best_cls) >= 0.85) and (not ambiguous_peak) and scale_stable and aspect_stable and (disp <= 0.15 * diag)
        if not self.template_memory.should_capture(self._frame_counter, stable):
            return
        cand_feat, _ = self._extract_template_feature(im, target_pos, target_sz, p=p)
        updated, anchor_sim = self.template_memory.try_update_adaptive(cand_feat, self._frame_counter)
        state["anchor_similarity"] = float(anchor_sim)
        if updated:
            logger.debug(
                "Updated slow-EMA adaptive template (frame=%d, anchor_sim=%.3f)",
                self._frame_counter,
                anchor_sim,
            )

    @profiled("tracker.native_total")
    def track(self, state, im, timestamp, attitude_sync=None, *, input_is_bgr=None):
        if input_is_bgr is not None:
            self._input_is_bgr = bool(input_is_bgr)
        with profile_span(self, "tracker.search_preprocess"):
            state.pop("tracking_anomaly", None)
            state.pop("reacquired", None)
            state.pop("recovery_confirming", None)
            state.pop("peak_rejected", None)
            self.kalman_observations.clear()
            self._frame_counter += 1
            if timestamp is not None and self.last_timestamp is not None:
                dt = timestamp - self.last_timestamp
                if dt <= 0:
                    dt = 1.0 / 30.0
            else:
                dt = 1.0 / 30.0
            self.last_timestamp = timestamp

            p = state["p"]
            window = state["window"]
            im_w = int(state["im_w"])
            im_h = int(state["im_h"])
            target_pos = np.asarray(state["target_pos"], dtype=np.float64).copy()
            target_sz = np.asarray(state["target_sz"], dtype=np.float64).copy()

            with profile_span(self, "tracker.egomotion"):
                dx_ego, dy_ego = 0.0, 0.0
                if attitude_sync is not None and timestamp is not None:
                    current_att = attitude_sync.get_interpolated_at_time(timestamp)
                    prev_att = state.get("prev_att")
                    if current_att is not None:
                        if prev_att is not None:
                            dx_ego, dy_ego = self.calculate_egomotion_offset_3axis(
                                target_pos, prev_att, current_att, im_w, im_h
                            )
                            target_pos[0] += dx_ego
                            target_pos[1] += dy_ego
                            for track in self.kalman_tracked_objects:
                                track.apply_egomotion_shift(dx_ego, dy_ego, dt)
                        state["prev_att"] = current_att
                state["egomotion_offset"] = (dx_ego, dy_ego)
                if self.box_guard is not None:
                    self.box_guard.shift(dx_ego, dy_ego)
                if self.policy.log_box_filter_enabled and self.box_filter.initialized and (dx_ego != 0.0 or dy_ego != 0.0):
                    self.box_filter.apply_egomotion_shift(dx_ego, dy_ego)
                if self._recovery_anchor is not None and (dx_ego != 0.0 or dy_ego != 0.0):
                    ax, ay, aw, ah = self._recovery_anchor
                    self._recovery_anchor = (
                        max(0.0, min(float(im_w), ax + dx_ego)),
                        max(0.0, min(float(im_h), ay + dy_ego)),
                        aw,
                        ah,
                    )
                if self._pending_valid and self._pending_box is not None and (dx_ego != 0.0 or dy_ego != 0.0):
                    px, py, pw, ph = self._pending_box
                    self._pending_box = (px + dx_ego, py + dy_ego, pw, ph)

            # Retain egomotion-compensated prior so low-confidence frames never drift the box.
            pre_update_pos = target_pos.copy()
            pre_update_sz = target_sz.copy()

            search_pos, search_sz, recovery_crop_side, recovery_scan, active_tpl_idx = self._select_search_window(
                p, im_w, im_h, target_pos, target_sz, dt, timestamp
            )

            if recovery_scan and recovery_crop_side > 0:
                s_x = float(recovery_crop_side)
                s_z = max(1e-6, s_x * (float(p.exemplar_size) / float(p.instance_size)))
                scale_z = float(p.exemplar_size) / s_z
            else:
                hc_z = search_sz[1] + p.context_amount * float(np.sum(search_sz))
                wc_z = search_sz[0] + p.context_amount * float(np.sum(search_sz))
                s_z = max(1e-6, math.sqrt(max(1e-6, wc_z * hc_z)))
                scale_z = p.exemplar_size / s_z
                d_search = (p.instance_size - p.exemplar_size) / 2.0
                pad = d_search / scale_z
                s_x = s_z + 2.0 * pad

            x_crop, crop_info = get_subwindow_tracking(
                im,
                search_pos,
                p.instance_size,
                python2round(s_x),
                self.avg_chans,
                out_mode="no_torch",
                image_ops=self.image_ops,
                return_mask=False,
                profiler=get_profiler(self),
                profile_prefix="tracker.search_crop",
            )
            if self.emit_debug_crops:
                location = cxy_wh_2_rect(search_pos, search_sz)
                roi = (location[0], location[1], location[0] + location[2], location[1] + location[3])
                target_preview, _ = self.draw_bounding_box_on_patch(
                    im_patch=x_crop,
                    roi=roi,
                    crop_info=crop_info,
                    model_sz=p.instance_size,
                    original_sz=python2round(s_x),
                )
                state["track_crop"] = target_preview
            else:
                state.pop("track_crop", None)

            x_crop = self.normalize(x_crop, is_bgr=self._input_is_bgr)
            z_feat = (
                self.template_memory.get_feature(active_tpl_idx)
                if (self.policy.template_memory_enabled and self.template_memory.anchor is not None)
                else state["z_state"]
            )

        meas_pos, meas_sz, p_score, best_cls, _ = self.update(
            x_crop,
            search_pos,
            search_sz * scale_z,
            window,
            scale_z,
            p,
            state=state,
            debug=True,
            window_influence_override=(0.0 if recovery_scan else None),
            disable_spatial_penalty=(recovery_scan or self.policy.log_box_filter_enabled),
            template_feature=z_feat,
        )
        state["p_score"] = float(p_score)
        state["recovery_scan"] = bool(recovery_scan)
        state["active_template_index"] = int(active_tpl_idx)

        peak_sep = float(state.get("peak_separation", 1.0))
        effective_min_sep = self.policy.min_peak_separation
        if (
            (not recovery_scan)
            and best_cls >= 0.95
            and state.get("_peak_centered", False)
            and float(state.get("_bg_median", 1.0)) < 0.20
        ):
            # Crisp high-confidence centered lock (low background floor, e.g. 0.01) with one
            # adjacent clutter peak (e.g. 0.99 vs 0.91): only hard-reject on duplicate peaks (< 0.03).
            # Covered lenses (uniformly high bg_median ~0.81) still hit the full min_peak_separation check.
            effective_min_sep = min(effective_min_sep, 0.03)
        peak_ok = (not self.policy.peak_separation_enabled) or (peak_sep >= effective_min_sep)
        ambiguous_peak = self.policy.peak_separation_enabled and (peak_sep < self.policy.ambiguous_peak_separation)
        if not peak_ok:
            state["peak_rejected"] = True

        with profile_span(self, "tracker.filter_and_guard"):
            state["neural_target_pos"] = meas_pos.copy()
            state["neural_target_sz"] = meas_sz.copy()

            # Clamp measurement inside frame bounds for confirmation/filtering checks.
            meas_pos = np.array(
                [max(0.0, min(float(im_w), float(meas_pos[0]))), max(0.0, min(float(im_h), float(meas_pos[1])))],
                dtype=np.float64,
            )
            meas_sz = np.array(
                [max(4.0, min(float(im_w), float(meas_sz[0]))), max(4.0, min(float(im_h), float(meas_sz[1])))],
                dtype=np.float64,
            )

            # 1) Spiral Recovery confirmation + immutable anchor cosine verification (works with or without box_guard)
            if recovery_scan:
                conf_ok = (best_cls >= self.CONFIDENCE_LOST_THRESHOLD) and peak_ok
                if not conf_ok:
                    self._clear_pending()
                    return self._hold_prior(state, pre_update_pos, pre_update_sz, best_cls, p, TrackerStatus.LOST, "Lighttrack Recovery Scan")

                required_hits = self.policy.reacquisition_confirmations + (1 if active_tpl_idx > 0 else 0)
                if self._pending_valid and self._pending_box is not None and same_recovery_candidate(
                    meas_pos[0], meas_pos[1], meas_sz[0], meas_sz[1], *self._pending_box
                ):
                    self._pending_hits += 1
                    self._pending_box = (float(meas_pos[0]), float(meas_pos[1]), float(meas_sz[0]), float(meas_sz[1]))
                else:
                    self._pending_valid = True
                    self._pending_hits = 1
                    self._pending_box = (float(meas_pos[0]), float(meas_pos[1]), float(meas_sz[0]), float(meas_sz[1]))
                    self._pending_template_idx = int(active_tpl_idx)
                    self._pending_recovery_side = int(recovery_crop_side)

                if self._pending_hits < required_hits:
                    state["recovery_confirming"] = True
                    return self._hold_prior(state, pre_update_pos, pre_update_sz, best_cls, p, TrackerStatus.LOST, "Lighttrack Confirming")

                if self.policy.template_memory_enabled and self.template_memory.anchor is not None:
                    cand_feat, _ = self._extract_template_feature(im, meas_pos, meas_sz, p=p)
                    sim_ok, anchor_sim = self.template_memory.verify_recovery_candidate(cand_feat)
                    state["anchor_similarity"] = float(anchor_sim)
                    if not sim_ok:
                        self._clear_pending()
                        if active_tpl_idx > 0:
                            self.template_memory.local_anchor_fallback = True
                        logger.warning(
                            "Rejected recovery candidate by anchor cosine similarity (%.3f < %.3f)",
                            anchor_sim,
                            self.policy.recovery_min_anchor_similarity,
                        )
                        return self._hold_prior(state, pre_update_pos, pre_update_sz, best_cls, p, TrackerStatus.LOST, "Lighttrack Anchor Mismatch")

                # Confirmed reacquisition!
                self._clear_pending()
                self._lost_since = None
                self._recovery_attempt = 0
                self._recovery_tile_index = 0
                self._low_conf_streak = 0
                self.template_memory.local_anchor_fallback = False
                self.status = TrackerStatus.TRACKING
                self.prev_target_sz = meas_sz.copy()
                self._recovery_anchor = (float(meas_pos[0]), float(meas_pos[1]), float(meas_sz[0]), float(meas_sz[1]))
                if self.policy.log_box_filter_enabled:
                    # Fix RV1106 bug: reset without calling correct() on the same frame.
                    self.box_filter.reset(meas_pos[0], meas_pos[1], meas_sz[0], meas_sz[1])
                if self.box_guard is not None:
                    self.kalman_tracked_objects.clear()
                    self.box_guard.reset(meas_pos, meas_sz, timestamp, im_w, im_h)
                    state["tracking_health"] = self.box_guard.guard.health(
                        "recovering", "reacquired", measurement_valid=True, scale_valid=True, ready=False
                    )
                state["target_pos"] = meas_pos
                state["target_sz"] = meas_sz
                state["cls_score"] = float(best_cls)
                state["p"] = p
                state["kalman_boxes"] = self.kalman_tracked_objects
                state["tracker_status"] = self.status.value
                state["reacquired"] = True
                return state

            # 2) GuardedTracker path (when box_guard is attached)
            if self.box_guard is not None:
                effective_cls = float(best_cls) if peak_ok else 0.0
                guarded = self.box_guard.process(self, state, timestamp, meas_pos, meas_sz, effective_cls, p)
                guarded["cls_score"] = float(best_cls)
                health = guarded.get("tracking_health") or {}
                if not peak_ok and isinstance(health, dict):
                    health["reason"] = "peak_separation_rejected"
                if health.get("status") == "lost":
                    self.status = TrackerStatus.LOST
                    if self._lost_since is None:
                        self._lost_since = 0.0 if timestamp is None else float(timestamp)
                elif health.get("measurement_valid"):
                    self._low_conf_streak = 0
                    self._lost_since = None
                    self._recovery_attempt = 0
                    self._recovery_tile_index = 0
                    self.status = TrackerStatus.TRACKING
                    cur_pos = guarded["target_pos"]
                    cur_sz = guarded["target_sz"]
                    self._recovery_anchor = (float(cur_pos[0]), float(cur_pos[1]), float(cur_sz[0]), float(cur_sz[1]))
                    if health.get("scale_valid"):
                        self._maybe_update_adaptive_template(
                            im, cur_pos, cur_sz, pre_update_pos, pre_update_sz, best_cls, ambiguous_peak, p, guarded
                        )
                else:
                    self._low_conf_streak += 1
                    if self._low_conf_streak >= self.LOST_MISS_THRESHOLD or self.box_guard.guard.needs_reacquisition:
                        self.status = TrackerStatus.LOST
                        if self._lost_since is None:
                            self._lost_since = 0.0 if timestamp is None else float(timestamp)
                    else:
                        self.status = TrackerStatus.UNCERTAIN
                guarded["tracker_status"] = self.status.value
                return guarded

            # 3) Standard / RV1106 pure path (box_guard is None)
            if best_cls < self.CONFIDENCE_LOST_THRESHOLD or not peak_ok:
                self._clear_pending()
                self._low_conf_streak += 1
                new_status = (
                    TrackerStatus.LOST
                    if self._low_conf_streak >= self.LOST_MISS_THRESHOLD
                    else TrackerStatus.UNCERTAIN
                )
                if new_status == TrackerStatus.LOST and self._lost_since is None:
                    self._lost_since = 0.0 if timestamp is None else float(timestamp)
                reason = "Peak Separation Rejected" if not peak_ok else "Lighttrack Unsure"
                logger.warning(
                    "Tracking rejected (cls=%.2f, sep=%.2f, status=%s); holding egomotion-compensated box",
                    best_cls,
                    peak_sep,
                    new_status.value,
                )
                return self._hold_prior(state, pre_update_pos, pre_update_sz, best_cls, p, new_status, reason)

            # Ambiguous peak requires multi-frame confirmation; sharp-peak scale
            # spikes are handled smoothly by BoxFilter.correct_robust() without
            # freezing the moving target center.
            if ambiguous_peak:
                required_hits = max(2, self.policy.reacquisition_confirmations)
                if self._pending_valid and self._pending_box is not None and same_recovery_candidate(
                    meas_pos[0], meas_pos[1], meas_sz[0], meas_sz[1], *self._pending_box
                ):
                    self._pending_hits += 1
                    self._pending_box = (float(meas_pos[0]), float(meas_pos[1]), float(meas_sz[0]), float(meas_sz[1]))
                else:
                    self._pending_valid = True
                    self._pending_hits = 1
                    self._pending_box = (float(meas_pos[0]), float(meas_pos[1]), float(meas_sz[0]), float(meas_sz[1]))
                    self._pending_template_idx = int(active_tpl_idx)
                    self._pending_recovery_side = 0
                if self._pending_hits < required_hits:
                    return self._hold_prior(
                        state,
                        pre_update_pos,
                        pre_update_sz,
                        best_cls,
                        p,
                        TrackerStatus.UNCERTAIN,
                        "Ambiguous Peak Confirmation",
                    )

            self._clear_pending()
            self._low_conf_streak = 0
            self._lost_since = None
            self._recovery_attempt = 0
            self._recovery_tile_index = 0
            self.status = TrackerStatus.TRACKING

            if self.policy.log_box_filter_enabled:
                if not self.box_filter.initialized or dt > 0.5:
                    # Fix RV1106 bug: reset without calling correct() on the same frame.
                    self.box_filter.reset(meas_pos[0], meas_pos[1], meas_sz[0], meas_sz[1])
                    target_pos = meas_pos
                    target_sz = meas_sz
                else:
                    conf_clamped = max(0.05, min(0.99, float(best_cls)))
                    inv_conf2 = (1.0 / conf_clamped) ** 2
                    center_var = max(1.0, 2.25 * inv_conf2)
                    log_size_var = max(0.0004, 0.0025 * inv_conf2)
                    est = self.box_filter.correct(
                        meas_pos[0], meas_pos[1], meas_sz[0], meas_sz[1], dt, center_var, log_size_var
                    )
                    target_pos = np.array(
                        [max(0.0, min(float(im_w), est.x)), max(0.0, min(float(im_h), est.y))],
                        dtype=np.float64,
                    )
                    target_sz = np.array(
                        [max(4.0, min(float(im_w), est.width)), max(4.0, min(float(im_h), est.height))],
                        dtype=np.float64,
                    )
                self.prev_target_sz = target_sz.copy()
                self.tracking_history.append(
                    {"x": float(target_pos[0]), "y": float(target_pos[1]), "width": float(target_sz[0]), "height": float(target_sz[1])}
                )
            else:
                from lighttrack_control.algorithms.tracking.tracked_point import match_tracks_to_observations

                target_pos = meas_pos
                target_sz = meas_sz
                max_size_change_ratio = 1.0 + 0.10 * (dt * 30.0)
                if self.prev_target_sz is not None and self.prev_target_sz[0] > 0 and self.prev_target_sz[1] > 0:
                    ratio_w = target_sz[0] / self.prev_target_sz[0]
                    ratio_h = target_sz[1] / self.prev_target_sz[1]
                    target_sz[0] = self.prev_target_sz[0] * float(
                        np.clip(ratio_w, 1.0 / max_size_change_ratio, max_size_change_ratio)
                    )
                    target_sz[1] = self.prev_target_sz[1] * float(
                        np.clip(ratio_h, 1.0 / max_size_change_ratio, max_size_change_ratio)
                    )
                self.prev_target_sz = target_sz.copy()

                self.kalman_observations.append((target_pos[0], target_pos[1], target_sz[0], target_sz[1]))
                for track in self.kalman_tracked_objects:
                    track.update_dt(dt)
                match_tracks_to_observations(
                    self.kalman_tracked_objects, self.kalman_observations, self.add_track, dt=dt
                )
                self.kalman_tracked_objects = [t for t in self.kalman_tracked_objects if t.is_valid()]

                for track in self.kalman_tracked_objects:
                    cx, cy, w, h = track.k_coords_float()
                    target_pos = np.array([cx, cy], dtype=np.float64)
                    target_sz = np.array([w, h], dtype=np.float64)
                    self.tracking_history.append({"x": cx, "y": cy, "width": w, "height": h})
                    characteristic_dim = math.sqrt(max(0.0, w * h))
                    rmsd_pos, rmsd_size = self.calculate_rmsd()
                    if rmsd_pos > 0 and rmsd_size > 0 and characteristic_dim > 0:
                        rmsd_pos /= characteristic_dim
                        rmsd_size /= characteristic_dim
                        self.rmsd_position_history.append(rmsd_pos)
                        self.rmsd_size_history.append(rmsd_size)

                        mean_pos = float(np.mean(self.rmsd_position_history))
                        std_pos = float(np.std(self.rmsd_position_history))
                        mean_size = float(np.mean(self.rmsd_size_history))
                        std_size = float(np.std(self.rmsd_size_history))
                        pos_min_ths = max(1e-4, mean_pos - 2.0 * std_pos)
                        pos_max_ths = mean_pos + 2.0 * std_pos
                        size_min_ths = max(1e-4, mean_size - 2.0 * std_size)
                        size_max_ths = mean_size + 2.0 * std_size
                        pos_thresholds = (pos_min_ths, pos_max_ths)
                        size_thresholds = (size_min_ths, size_max_ths)

                        track.adjust_filter(rmsd_pos, rmsd_size, pos_thresholds, size_thresholds, dt=dt)
                        if not self.policy.template_memory_enabled:
                            if rmsd_pos < pos_min_ths and rmsd_size < size_min_ths and best_cls > 0.72:
                                if self.im_for_train is not None:
                                    im_2_train, (update_pos, update_sz) = self.im_for_train
                                    anchor_img = self.update_z_state(
                                        im_2_train, update_pos, update_sz, state=state
                                    )
                                    if anchor_img is not None:
                                        state["anchor_img"] = anchor_img
                            if (rmsd_pos < pos_min_ths or rmsd_size < size_min_ths) and best_cls > 0.725:
                                self.im_for_train = (im.copy(), (target_pos.copy(), target_sz.copy()))

            self._recovery_anchor = (float(target_pos[0]), float(target_pos[1]), float(target_sz[0]), float(target_sz[1]))
            self._maybe_update_adaptive_template(
                im, target_pos, target_sz, pre_update_pos, pre_update_sz, best_cls, ambiguous_peak, p, state
            )

            state["kalman_boxes"] = self.kalman_tracked_objects
            state["target_pos"] = target_pos
            state["target_sz"] = target_sz
            state["cls_score"] = best_cls
            state["p"] = p
            state["tracker_status"] = self.status.value
            return state

    def _hold_prior(self, state, pre_update_pos, pre_update_sz, best_cls, p, status, anomaly):
        self.status = status
        held_pos = np.array(
            [
                max(0.0, min(float(state["im_w"]), float(pre_update_pos[0]))),
                max(0.0, min(float(state["im_h"]), float(pre_update_pos[1]))),
            ],
            dtype=np.float64,
        )
        state["target_pos"] = held_pos
        state["target_sz"] = pre_update_sz.copy()
        state["cls_score"] = float(best_cls)
        state["p"] = p
        state["tracker_status"] = self.status.value
        state["tracking_anomaly"] = anomaly
        return state

    def calculate_rmsd(self):
        return calculate_rmsd(list(self.tracking_history))

    def grids(self, p):
        sz = p.score_size
        sz_x = sz // 2
        sz_y = sz // 2
        x, y = np.meshgrid(
            np.arange(0, sz) - np.floor(float(sz_x)),
            np.arange(0, sz) - np.floor(float(sz_y)),
        )
        self.grid_to_search_x = x * p.total_stride + p.instance_size // 2
        self.grid_to_search_y = y * p.total_stride + p.instance_size // 2

    @staticmethod
    def change(r):
        safe_r = np.maximum(r, 1e-6)
        return np.maximum(safe_r, 1.0 / safe_r)

    @staticmethod
    def sz(w, h):
        pad = (w + h) * 0.5
        return np.sqrt(np.maximum((w + pad) * (h + pad), 0.0))

    @staticmethod
    def sz_wh(wh):
        pad = (wh[0] + wh[1]) * 0.5
        return math.sqrt(max((wh[0] + pad) * (wh[1] + pad), 0.0))

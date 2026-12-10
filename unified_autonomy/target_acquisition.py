"""YOLOv7-tiny RKNN -> LightTrack target confirmation and ROI handoff pipeline."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Optional, Sequence

from unified_autonomy.config import TargetAcquisitionConfig
from unified_autonomy.types import BoundingBox, Vec3, YoloDetection


@dataclass(frozen=True)
class ConfirmedTarget:
    timestamp: float
    class_name: str
    confidence: float
    bbox: BoundingBox
    world_pos: Optional[Vec3]
    estimated_range_m: Optional[float]
    hits: int


class TargetAcquisitionPipeline:
    """Confirms YOLOv7-tiny RKNN detections before handing off ROI to LightTrack.

    Applies class/confidence/area filtering, K-of-N temporal consistency (IoU or
    center proximity), and spatial deduplication against already-claimed swarm targets.
    """

    def __init__(self, cfg: Optional[TargetAcquisitionConfig] = None) -> None:
        self.cfg = cfg or TargetAcquisitionConfig()
        self._window: Deque[Optional[YoloDetection]] = deque(
            maxlen=max(1, self.cfg.confirm_window)
        )
        self._anchor_bbox: Optional[BoundingBox] = None
        self._last_hit_ts: Optional[float] = None

    def reset(self) -> None:
        self._window.clear()
        self._anchor_bbox = None
        self._last_hit_ts = None

    @property
    def has_candidate(self) -> bool:
        return sum(1 for item in self._window if item is not None) > 0

    def _is_valid_detection(self, det: YoloDetection) -> bool:
        if det.class_name not in self.cfg.allowed_classes:
            return False
        if det.confidence < self.cfg.min_confidence:
            return False
        area = det.bbox.area
        frame_area = float(max(1, det.frame_width * det.frame_height))
        if area < self.cfg.min_bbox_area_px:
            return False
        if (area / frame_area) > self.cfg.max_bbox_area_ratio:
            return False
        return True

    def _is_claimed(
        self, det: YoloDetection, claimed_positions: Sequence[Vec3]
    ) -> bool:
        if det.estimated_world_pos is None or not det.estimated_world_pos.is_finite():
            return False
        for pos in claimed_positions:
            if pos.is_finite() and det.estimated_world_pos.distance_xy(pos) <= self.cfg.claim_cluster_radius_m:
                return True
        return False

    def _matches_anchor(self, det: YoloDetection) -> bool:
        if self._anchor_bbox is None:
            return True
        if det.bbox.iou(self._anchor_bbox) >= 0.25:
            return True
        cx1, cy1 = det.bbox.center
        cx2, cy2 = self._anchor_bbox.center
        diag = max(1.0, (self._anchor_bbox.w ** 2 + self._anchor_bbox.h ** 2) ** 0.5)
        return (((cx1 - cx2) ** 2 + (cy1 - cy2) ** 2) ** 0.5) <= 1.5 * diag

    def update(
        self,
        now: float,
        detections: Sequence[YoloDetection],
        claimed_target_positions: Sequence[Vec3] = (),
    ) -> Optional[ConfirmedTarget]:
        if (
            self._last_hit_ts is not None
            and (now - self._last_hit_ts) > self.cfg.candidate_timeout_s
        ):
            self.reset()

        valid = [
            d
            for d in detections
            if self._is_valid_detection(d)
            and not self._is_claimed(d, claimed_target_positions)
        ]

        if not valid:
            self._window.append(None)
            return None

        # Prefer highest-confidence detection matching current candidate track.
        matching = [d for d in valid if self._matches_anchor(d)]
        chosen = max(matching if matching else valid, key=lambda d: d.confidence)

        if not matching and self._anchor_bbox is not None:
            # Switched to a different object in frame -> start fresh confirmation window.
            self.reset()

        self._anchor_bbox = chosen.bbox
        self._last_hit_ts = now
        self._window.append(chosen)

        hits = [d for d in self._window if d is not None]
        if len(hits) >= self.cfg.confirm_hits:
            avg_conf = sum(d.confidence for d in hits) / float(len(hits))
            return ConfirmedTarget(
                timestamp=chosen.timestamp,
                class_name=chosen.class_name,
                confidence=avg_conf,
                bbox=chosen.bbox,
                world_pos=chosen.estimated_world_pos,
                estimated_range_m=chosen.estimated_range_m,
                hits=len(hits),
            )
        return None

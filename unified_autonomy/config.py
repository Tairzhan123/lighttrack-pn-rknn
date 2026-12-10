"""Configuration loader for RK3588 and RK3576 unified autonomy profiles."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, Tuple


@dataclass(frozen=True)
class HardwareConfig:
    platform: str = "rk3588"
    autopilot: str = "arducopter"
    npu_cores: int = 3
    lighttrack_runtime_config: str = "configs/runtime.rk3588.json"
    detector_cores: Tuple[str, ...] = ("NPU_CORE_0",)
    lighttrack_search_core: str = "NPU_CORE_0"
    lighttrack_template_core: str = "NPU_CORE_1"
    wildnav_cores: Tuple[str, ...] = ("NPU_CORE_1", "NPU_CORE_2")
    pause_wildnav_in_terminal: bool = True
    detector_model: str = "models/rk3588/yolov7_tiny_cap.rknn"
    tracker_template_model: str = "models/rk3588/lighttrack_init_rk3588_int8.rknn"
    tracker_search_model: str = "models/rk3588/lighttrack_update_rk3588_256_int8.rknn"
    wildnav_superpoint_model: str = "models/rk3588/superpoint_800_640x640.rknn"
    wildnav_lightglue_model: str = "models/rk3588/superpoint_lightglue.rknn"
    control_loop_hz: float = 30.0
    detector_search_hz: float = 10.0
    wildnav_denied_hz: float = 1.0
    wildnav_antispoof_hz: float = 0.33


@dataclass(frozen=True)
class MissionConfig:
    base_transit_alt_m: float = 25.0
    altitude_layer_step_m: float = 3.0
    altitude_layers: int = 5
    sector_arrival_radius_m: float = 8.0
    reattack_climb_alt_m: float = 22.0
    max_reattacks: int = 2
    target_lost_timeout_s: float = 2.5
    low_battery_rtb_pct: float = 22.0
    critical_battery_land_pct: float = 12.0
    min_safe_agl_m: float = 3.5
    terminal_commit_range_m: float = 6.0
    lighttrack_confirm_frames: int = 5


@dataclass(frozen=True)
class NavigationConfig:
    min_satellites: int = 6
    max_hdop: float = 2.5
    gps_timeout_s: float = 1.5
    spoof_vel_diff_mps: float = 3.0
    spoof_pos_jump_m: float = 15.0
    spoof_wildnav_diff_m: float = 45.0
    suspect_to_denied_s: float = 1.5
    suspect_to_gnss_s: float = 3.0
    gnss_recovery_clean_s: float = 12.0
    gnss_recovery_vel_diff_mps: float = 1.5
    gnss_recovery_pos_diff_m: float = 25.0
    wildnav_min_inliers: int = 25
    wildnav_scale_min: float = 0.85
    wildnav_scale_max: float = 1.15
    wildnav_base_sigma_m: float = 12.0
    wildnav_mahalanobis_chi2: float = 9.21
    wildnav_confirm_fixes: int = 2
    wildnav_stale_timeout_s: float = 15.0
    optflow_min_quality: float = 0.30
    optflow_loss_timeout_s: float = 5.0


@dataclass(frozen=True)
class ObstacleAvoidanceConfig:
    terminal_inhibit_range_m: float = 25.0
    soft_corridor_min_agl_m: float = 4.0
    soft_corridor_lateral_margin_m: float = 1.5
    neighbor_repulsion_radius_m: float = 8.0


@dataclass(frozen=True)
class TargetAcquisitionConfig:
    allowed_classes: Tuple[str, ...] = ("vehicle", "truck", "target", "tank", "person")
    min_confidence: float = 0.55
    confirm_hits: int = 3
    confirm_window: int = 5
    min_bbox_area_px: float = 400.0
    max_bbox_area_ratio: float = 0.55
    claim_cluster_radius_m: float = 15.0
    candidate_timeout_s: float = 1.5


@dataclass(frozen=True)
class SwarmConfig:
    comms_isolated_timeout_s: float = 5.0
    peer_dead_timeout_s: float = 6.0
    target_priority_bonus: float = 1000.0
    default_salvo_size: int = 1


@dataclass(frozen=True)
class ArbiterConfig:
    watchdog_timeout_s: float = 0.20
    max_pitch_rad: float = 0.75
    max_roll_rad: float = 0.75
    min_thrust: float = 0.08
    max_thrust: float = 0.92
    default_hover_thrust: float = 0.48


@dataclass(frozen=True)
class UnifiedConfig:
    hardware: HardwareConfig = field(default_factory=HardwareConfig)
    mission: MissionConfig = field(default_factory=MissionConfig)
    navigation: NavigationConfig = field(default_factory=NavigationConfig)
    obstacle_avoidance: ObstacleAvoidanceConfig = field(
        default_factory=ObstacleAvoidanceConfig
    )
    target_acquisition: TargetAcquisitionConfig = field(
        default_factory=TargetAcquisitionConfig
    )
    swarm: SwarmConfig = field(default_factory=SwarmConfig)
    arbiter: ArbiterConfig = field(default_factory=ArbiterConfig)


def _load_hardware(raw: Dict[str, Any]) -> HardwareConfig:
    npu = raw.get("npu_allocation", {})
    models = raw.get("models", {})
    rates = raw.get("rates_hz", {})
    return HardwareConfig(
        platform=str(raw.get("platform", "rk3588")),
        autopilot=str(raw.get("autopilot", "arducopter")),
        npu_cores=int(raw.get("npu_cores", 3)),
        lighttrack_runtime_config=str(
            raw.get("lighttrack_runtime_config", "configs/runtime.rk3588.json")
        ),
        detector_cores=tuple(npu.get("detector_cores", ("NPU_CORE_0",))),
        lighttrack_search_core=str(npu.get("lighttrack_search_core", "NPU_CORE_0")),
        lighttrack_template_core=str(npu.get("lighttrack_template_core", "NPU_CORE_1")),
        wildnav_cores=tuple(npu.get("wildnav_cores", ("NPU_CORE_1", "NPU_CORE_2"))),
        pause_wildnav_in_terminal=bool(npu.get("pause_wildnav_in_terminal", True)),
        detector_model=str(models.get("detector", "models/rk3588/yolov7_tiny_cap.rknn")),
        tracker_template_model=str(
            models.get("tracker_template", "models/rk3588/lighttrack_init_rk3588_int8.rknn")
        ),
        tracker_search_model=str(
            models.get("tracker_search", "models/rk3588/lighttrack_update_rk3588_256_int8.rknn")
        ),
        wildnav_superpoint_model=str(
            models.get("wildnav_superpoint", "models/rk3588/superpoint_800_640x640.rknn")
        ),
        wildnav_lightglue_model=str(
            models.get("wildnav_lightglue", "models/rk3588/superpoint_lightglue.rknn")
        ),
        control_loop_hz=float(rates.get("control_loop", 30.0)),
        detector_search_hz=float(rates.get("detector_search", 10.0)),
        wildnav_denied_hz=float(rates.get("wildnav_denied", 1.0)),
        wildnav_antispoof_hz=float(rates.get("wildnav_antispoof", 0.33)),
    )


def load_unified_config(path: str | Path) -> UnifiedConfig:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    ta_raw = dict(data.get("target_acquisition", {}))
    if "allowed_classes" in ta_raw:
        ta_raw["allowed_classes"] = tuple(ta_raw["allowed_classes"])
    return UnifiedConfig(
        hardware=_load_hardware(data.get("hardware", {})),
        mission=MissionConfig(**data.get("mission", {})),
        navigation=NavigationConfig(**data.get("navigation", {})),
        obstacle_avoidance=ObstacleAvoidanceConfig(**data.get("obstacle_avoidance", {})),
        target_acquisition=TargetAcquisitionConfig(**ta_raw),
        swarm=SwarmConfig(**data.get("swarm", {})),
        arbiter=ArbiterConfig(**data.get("arbiter", {})),
    )


def default_config_path(platform: str = "rk3588") -> Path:
    repo_root = Path(__file__).resolve().parent.parent
    return repo_root / "configs" / f"unified.{platform}.json"

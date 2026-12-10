"""Shared domain types, state enums, telemetry and MAVLink command models."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Dict, List, Optional, Tuple


def is_finite_vec(values: Tuple[float, ...]) -> bool:
    return all(math.isfinite(v) for v in values)


class MissionState(str, Enum):
    INIT = "INIT"
    PREFLIGHT_SYNC = "PREFLIGHT_SYNC"
    SWARM_AUCTION = "SWARM_AUCTION"
    TAKEOFF = "TAKEOFF"
    TRANSIT_TO_AREA = "TRANSIT_TO_AREA"
    AREA_SEARCH = "AREA_SEARCH"
    TARGET_VERIFY = "TARGET_VERIFY"
    TERMINAL_TRACK_PN = "TERMINAL_TRACK_PN"
    REATTACK_CLIMB = "REATTACK_CLIMB"
    IMPACT_DONE = "IMPACT_DONE"
    RTB_LAND = "RTB_LAND"
    EMERGENCY_LAND = "EMERGENCY_LAND"


class TerminalSubState(str, Enum):
    INACTIVE = "INACTIVE"
    LT_INIT = "LT_INIT"
    LT_FLIGHT = "LT_FLIGHT"
    LT_COORDINATE = "LT_COORDINATE"
    LT_RECOVERY = "LT_RECOVERY"


class NavState(str, Enum):
    NAV_GNSS_PRIMARY = "NAV_GNSS_PRIMARY"
    NAV_GNSS_SUSPECT = "NAV_GNSS_SUSPECT"
    NAV_MAP_AIDED = "NAV_MAP_AIDED"
    NAV_DEAD_RECKONING = "NAV_DEAD_RECKONING"
    NAV_ATTITUDE_ONLY = "NAV_ATTITUDE_ONLY"


class EkfSourceSet(int, Enum):
    """ArduCopter EKF3 source set indices (MAV_CMD_SET_EKF_SOURCE_SET)."""

    SRC1_GPS = 1
    SRC2_OPTFLOW_EXTNAV = 2
    SRC3_OPTFLOW_DR = 3


class OAPolicy(str, Enum):
    FULL = "FULL"
    SOFT_CORRIDOR = "SOFT_CORRIDOR"
    INHIBIT_FRONT = "INHIBIT_FRONT"


class ControlSlot(str, Enum):
    IDLE = "IDLE"
    TRAJECTORY = "TRAJECTORY"
    PN_TERMINAL = "PN_TERMINAL"
    SAFE_HOLD = "SAFE_HOLD"


class CommsState(str, Enum):
    MESH_OK = "MESH_OK"
    COMMS_ISOLATED = "COMMS_ISOLATED"


class TaskType(str, Enum):
    AREA_SECTOR = "AREA_SECTOR"
    POINT_TARGET = "POINT_TARGET"


class MavlinkCommandType(str, Enum):
    POSITION_TARGET_LOCAL_NED = "SET_POSITION_TARGET_LOCAL_NED"
    ATTITUDE_TARGET = "SET_ATTITUDE_TARGET"
    SAFE_HOLD_NED = "SAFE_HOLD_NED"
    SET_EKF_SOURCE_SET = "MAV_CMD_SET_EKF_SOURCE_SET"
    VISION_POSITION_ESTIMATE = "VISION_POSITION_ESTIMATE"


@dataclass(frozen=True)
class Vec3:
    x: float
    y: float
    z: float

    def distance_xy(self, other: "Vec3") -> float:
        return math.hypot(self.x - other.x, self.y - other.y)

    def distance_3d(self, other: "Vec3") -> float:
        return math.sqrt(
            (self.x - other.x) ** 2 + (self.y - other.y) ** 2 + (self.z - other.z) ** 2
        )

    def norm_xy(self) -> float:
        return math.hypot(self.x, self.y)

    def is_finite(self) -> bool:
        return is_finite_vec((self.x, self.y, self.z))


@dataclass(frozen=True)
class BoundingBox:
    x: float
    y: float
    w: float
    h: float

    @property
    def area(self) -> float:
        return max(0.0, self.w) * max(0.0, self.h)

    @property
    def center(self) -> Tuple[float, float]:
        return (self.x + 0.5 * self.w, self.y + 0.5 * self.h)

    def iou(self, other: "BoundingBox") -> float:
        x1 = max(self.x, other.x)
        y1 = max(self.y, other.y)
        x2 = min(self.x + self.w, other.x + other.w)
        y2 = min(self.y + self.h, other.y + other.h)
        inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        union = self.area + other.area - inter
        if union <= 1e-9:
            return 0.0
        return inter / union


@dataclass(frozen=True)
class MissionTask:
    task_id: str
    task_type: TaskType
    position: Vec3
    priority: float = 1.0
    salvo_size: int = 1
    waypoints: Tuple[Vec3, ...] = ()
    metadata: Dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class GnssMeasurement:
    timestamp: float
    valid: bool
    satellites: int
    hdop: float
    position: Vec3
    velocity: Vec3


@dataclass(frozen=True)
class OpticalFlowMeasurement:
    timestamp: float
    quality: float  # 0.0 .. 1.0
    velocity: Vec3  # horizontal velocity in local ENU/NED frame
    range_agl_m: float
    range_valid: bool = True


@dataclass(frozen=True)
class WildNavFix:
    timestamp: float
    position: Vec3  # local map/EKF frame converted from geodetic lat/lon
    inliers: int
    scale_ratio: float
    reprojection_err_px: float = 1.0
    valid: bool = True


@dataclass(frozen=True)
class EkfTelemetry:
    timestamp: float
    position: Vec3
    velocity: Vec3
    roll_rad: float
    pitch_rad: float
    yaw_rad: float
    pos_std_xy_m: float = 2.0
    alt_agl_m: float = 0.0
    hover_thrust: float = 0.48
    battery_pct: float = 100.0
    armed: bool = True
    ekf_healthy: bool = True
    sensors_ready: bool = True
    rknn_ready: bool = True


@dataclass(frozen=True)
class YoloDetection:
    timestamp: float
    class_name: str
    confidence: float
    bbox: BoundingBox
    frame_width: int = 1280
    frame_height: int = 720
    estimated_world_pos: Optional[Vec3] = None
    estimated_range_m: Optional[float] = None


@dataclass(frozen=True)
class LightTrackStatus:
    timestamp: float
    active: bool
    locked: bool
    confidence: float
    bbox: Optional[BoundingBox] = None
    estimated_range_m: Optional[float] = None
    recovery_active: bool = False
    edge_partial: bool = False
    impact_imminent: bool = False


@dataclass(frozen=True)
class TrajectorySetpoint:
    timestamp: float
    mode: str  # "PVA", "VEL", "HOLD"
    position: Vec3
    velocity: Vec3
    acceleration: Vec3 = field(default_factory=lambda: Vec3(0.0, 0.0, 0.0))
    yaw_rad: float = 0.0
    safety_scale: float = 1.0


@dataclass(frozen=True)
class AttitudeThrustSetpoint:
    timestamp: float
    roll_rad: float
    pitch_rad: float
    yaw_rate_rad_s: float
    thrust: float
    yaw_rad: Optional[float] = None


@dataclass(frozen=True)
class VisionPositionEstimateMsg:
    timestamp: float
    position: Vec3
    sigma_xy_m: float
    mahalanobis_sq: float


@dataclass(frozen=True)
class OAPolicyDirective:
    policy: OAPolicy
    front_dtof_enabled: bool
    front_cam_ttc_enabled: bool
    side_dtof_enabled: bool
    min_agl_floor_m: float
    allow_hold_stop: bool
    neighbor_repulsion_radius_m: float


@dataclass(frozen=True)
class NpuAllocationDirective:
    platform: str
    detector_enabled: bool
    lighttrack_enabled: bool
    wildnav_enabled: bool
    wildnav_rate_hz: float
    detector_cores: Tuple[str, ...]
    lighttrack_cores: Tuple[str, ...]
    wildnav_cores: Tuple[str, ...]


@dataclass(frozen=True)
class ArbiterOutput:
    timestamp: float
    active_slot: ControlSlot
    command_type: MavlinkCommandType
    watchdog_tripped: bool
    payload: Dict[str, float]
    bumpless_sync: Optional[Dict[str, float]] = None

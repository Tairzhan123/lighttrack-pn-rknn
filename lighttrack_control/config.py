"""Configuration loading without hardware or third-party imports (RK3588 & RK3576 ready)."""

from dataclasses import dataclass, field, fields
import json
import math
from pathlib import Path
from typing import Optional, Tuple, Union

_PLATFORM_ALLOWED_MASKS = {
    "rk3588": ("AUTO", "NPU_CORE_0", "NPU_CORE_1", "NPU_CORE_2", "NPU_CORE_0_1", "NPU_CORE_0_1_2"),
    "rk3576": ("AUTO", "NPU_CORE_0", "NPU_CORE_1", "NPU_CORE_0_1"),
}

_PLATFORM_DEFAULT_DETECTOR_MASKS = {
    "rk3588": ("NPU_CORE_0", "NPU_CORE_1", "NPU_CORE_2"),
    "rk3576": ("NPU_CORE_0", "NPU_CORE_1"),
}


@dataclass(frozen=True)
class HardwareConfig:
    platform: str = "rk3588"
    tracker_z_core_mask: str = "NPU_CORE_1"
    tracker_x_core_mask: str = "NPU_CORE_0"
    detector_tpes: int = 3
    detector_core_masks: Tuple[str, ...] = ()
    tracker_even: int = 1
    tracker_exemplar_size: int = 0
    tracker_input_rgb: bool = False
    tracker_input_uint8: bool = False
    emit_debug_crops: bool = False

    def resolved_detector_masks(self):
        if self.detector_core_masks:
            return tuple(self.detector_core_masks)
        return _PLATFORM_DEFAULT_DETECTOR_MASKS[self.platform]


@dataclass(frozen=True)
class CameraConfig:
    device: Union[int, str] = 33
    width: int = 1920
    height: int = 1080
    fps: int = 60
    timestamp_source: str = "monotonic"
    pixel_format: str = "UYVY"
    buffer_count: int = 4
    read_timeout_ms: int = 1000


@dataclass(frozen=True)
class VideoConfig:
    width: int = 1280
    height: int = 720


@dataclass(frozen=True)
class ImageProcessingConfig:
    backend: str = "cpu"
    rga_library: str = "../build/liblighttrack_rga.so"
    allow_cpu_fallback: bool = True
    color_space: str = "bt601_limited"


@dataclass(frozen=True)
class RecordingConfig:
    enabled: bool = False
    path: str = "../recordings/flight.mp4"
    codec: str = "h264"
    overwrite: bool = False


@dataclass(frozen=True)
class PreviewConfig:
    enabled: bool = False
    host: str = "127.0.0.1"
    port: int = 17833
    jpeg_quality: int = 78


@dataclass(frozen=True)
class NetworkConfig:
    remote_host: str = "192.168.1.101"
    video_port: int = 3452
    detection_port: int = 12345
    listen_host: str = "0.0.0.0"
    listen_port: int = 4444
    heartbeat_message: str = "ruska"


@dataclass(frozen=True)
class MavlinkConfig:
    device: str = "/dev/ttyACM0"
    baud: int = 921600


@dataclass(frozen=True)
class PtzConfig:
    type: str = "none"
    device: str = "/dev/ttyUSB0"
    baud: int = 2400
    address: int = 1
    command_timeout_s: float = 0.25


@dataclass(frozen=True)
class ModelConfig:
    tracker_template: str = "z_model_normal.rknn"
    tracker_search: str = "x_model_normal.rknn"
    detector: str = "rknnModel/yolov7_tiny_cap.rknn"
    calibration: str = "camera.yaml"


@dataclass(frozen=True)
class FlightLoggingConfig:
    enabled: bool = False
    directory: str = "../logs"
    sync_interval_s: float = 1.0


@dataclass(frozen=True)
class TrackerGuardConfig:
    enabled: bool = False
    window_s: float = 0.5
    max_size_log_rate: float = 1.2
    max_aspect_log_rate: float = 1.2
    size_slack: float = 1.15
    aspect_slack: float = 1.30
    center_slack: float = 0.5
    max_center_speed_boxes_s: float = 3.0
    recovery_s: float = 0.5
    reacquire_s: float = 0.75
    lost_timeout_s: float = 3.0
    max_frame_gap_s: float = 0.5
    min_confidence: float = 0.7
    edge_margin_px: float = 2.0


@dataclass(frozen=True)
class TrackerPolicyConfig:
    """Independently toggleable RV1106-ported tracking policies for A/B testing."""

    peak_separation_enabled: bool = True
    min_peak_separation: float = 0.25
    ambiguous_peak_separation: float = 0.38
    template_memory_enabled: bool = True
    recovery_min_anchor_similarity: float = 0.40
    template_ema_alpha: float = 0.05
    template_stable_streak: int = 30
    template_update_interval: int = 90
    log_box_filter_enabled: bool = True
    spiral_recovery_enabled: bool = True
    local_recovery_s: float = 2.0
    reacquisition_confirmations: int = 2
    scale_jump_ratio: float = 1.20


@dataclass(frozen=True)
class PnGuidanceConfig:
    """Proportional Navigation gains and acceleration limits (tuned on QUAD_X_615_SIYI_N7 SysID)."""

    n_lat: float = 3.0
    n_vert: float = 3.0
    base_acceleration: float = 3.0
    sprint_acceleration: float = 5.5
    drag_coeff: float = 0.020
    max_a_lon_rate: float = 25.0
    max_a_z_rate: float = 15.0
    max_a_lat: float = 12.0
    max_a_lon: float = 10.0
    min_a_z: float = -6.5
    max_a_z: float = 10.0


@dataclass(frozen=True)
class VehicleControllerConfig:
    """Airframe-specific attitude, slew-rate, smoothing, and thrust-scaling parameters."""

    hover_throttle: float = 0.305
    thst_expo: float = 0.68
    tilt_limit_deg: float = 45.0
    max_roll_rate: float = 3.5
    max_pitch_rate: float = 3.0
    max_yaw_rate: float = 2.0
    min_thrust_coeff: float = 0.15
    max_thrust: float = 0.88
    roll_smooth_tau_s: float = 0.036
    pitch_smooth_tau_s: float = 0.093
    yaw_smooth_tau_s: float = 0.048
    thrust_gain_da_z_du: Optional[float] = 25.145
    camera_pitch_deg: float = 0.0
    fov_pitch_guard_enabled: bool = True
    fov_top_margin_px: float = 48.0


def load_vehicle_profile_sections(profile_path):
    """Extract pn_guidance and controller dictionaries from a shared vehicle SysID JSON profile."""
    raw = json.loads(Path(profile_path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Vehicle profile must be a JSON object")

    pn_raw = raw.get("pn_guidance", {})
    ctrl_raw = raw.get("controller", {})
    if not isinstance(pn_raw, dict) or not isinstance(ctrl_raw, dict):
        raise ValueError("Vehicle profile pn_guidance and controller sections must be JSON objects")

    pn_data = dict(pn_raw)
    ctrl_data = dict(ctrl_raw)
    if "hover_throttle" not in ctrl_data and "hover_throttle" in raw:
        ctrl_data["hover_throttle"] = raw["hover_throttle"]
    if "thst_expo" not in ctrl_data and "thst_expo" in raw:
        ctrl_data["thst_expo"] = raw["thst_expo"]
    pending = raw.get("pending_identification", {})
    if isinstance(pending, dict):
        if ctrl_data.get("thrust_gain_da_z_du") is None and pending.get("thrust_gain_da_z_du") is not None:
            ctrl_data["thrust_gain_da_z_du"] = pending["thrust_gain_da_z_du"]
    return pn_data, ctrl_data


def _resolve_relative(base_dir, raw_path):
    target = Path(raw_path).expanduser()
    return str(target if target.is_absolute() else base_dir / target)


@dataclass(frozen=True)
class AppConfig:
    hardware: HardwareConfig = field(default_factory=HardwareConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    video: VideoConfig = field(default_factory=VideoConfig)
    image_processing: ImageProcessingConfig = field(default_factory=ImageProcessingConfig)
    recording: RecordingConfig = field(default_factory=RecordingConfig)
    preview: PreviewConfig = field(default_factory=PreviewConfig)
    network: NetworkConfig = field(default_factory=NetworkConfig)
    mavlink: MavlinkConfig = field(default_factory=MavlinkConfig)
    ptz: PtzConfig = field(default_factory=PtzConfig)
    models: ModelConfig = field(default_factory=ModelConfig)
    logging: FlightLoggingConfig = field(default_factory=FlightLoggingConfig)
    tracker_guard: TrackerGuardConfig = field(default_factory=TrackerGuardConfig)
    tracker_policy: TrackerPolicyConfig = field(default_factory=TrackerPolicyConfig)
    pn_guidance: PnGuidanceConfig = field(default_factory=PnGuidanceConfig)
    controller: VehicleControllerConfig = field(default_factory=VehicleControllerConfig)
    vehicle_profile: str = ""
    stable_frame_threshold: int = 30
    attitude_history_size: int = 500
    static_debug: bool = False

    @classmethod
    def load(cls, path):
        """Resolve asset paths relative to the configuration file, not cwd."""
        path = Path(path).resolve()
        raw = json.loads(path.read_text())
        if not isinstance(raw, dict):
            raise ValueError("Configuration must be a JSON object")
        unknown = raw.keys() - {item.name for item in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")

        profile_pn = {}
        profile_ctrl = {}
        raw_profile = raw.pop("vehicle_profile", "")
        if not isinstance(raw_profile, str):
            raise ValueError("vehicle_profile must be a string path")
        resolved_profile = ""
        if raw_profile.strip():
            resolved_profile = _resolve_relative(path.parent, raw_profile)
            if Path(resolved_profile).is_file():
                profile_pn, profile_ctrl = load_vehicle_profile_sections(resolved_profile)

        sections = {}
        for name, section_type in (
            ("hardware", HardwareConfig),
            ("camera", CameraConfig),
            ("video", VideoConfig),
            ("image_processing", ImageProcessingConfig),
            ("recording", RecordingConfig),
            ("preview", PreviewConfig),
            ("network", NetworkConfig),
            ("mavlink", MavlinkConfig),
            ("ptz", PtzConfig),
            ("models", ModelConfig),
            ("logging", FlightLoggingConfig),
            ("tracker_guard", TrackerGuardConfig),
            ("tracker_policy", TrackerPolicyConfig),
            ("pn_guidance", PnGuidanceConfig),
            ("controller", VehicleControllerConfig),
        ):
            section = raw.pop(name, {})
            if not isinstance(section, dict):
                raise ValueError(f"{name} must be an object")
            if name == "pn_guidance" and profile_pn:
                merged = dict(profile_pn)
                merged.update(section)
                section = merged
            elif name == "controller" and profile_ctrl:
                merged = dict(profile_ctrl)
                merged.update(section)
                section = merged
            if name == "hardware":
                section = dict(section)
                if "detector_core_masks" in section and isinstance(section["detector_core_masks"], list):
                    section["detector_core_masks"] = tuple(section["detector_core_masks"])
                if section.get("platform") == "rk3576":
                    section.setdefault("tracker_z_core_mask", "NPU_CORE_1")
                    section.setdefault("tracker_x_core_mask", "NPU_CORE_0")
                    section.setdefault("detector_tpes", 2)
            try:
                sections[name] = section_type(**section)
            except TypeError as exc:
                raise ValueError(f"Invalid {name} configuration: {exc}") from exc

        models = sections["models"]
        resolved_models = {}
        for item in fields(ModelConfig):
            value = getattr(models, item.name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"models.{item.name} must be a nonempty path")
            resolved_models[item.name] = _resolve_relative(path.parent, value)
        sections["models"] = ModelConfig(**resolved_models)

        image_config = sections["image_processing"]
        if not isinstance(image_config.rga_library, str) or not image_config.rga_library.strip():
            raise ValueError("image_processing.rga_library must be a nonempty path")
        sections["image_processing"] = ImageProcessingConfig(
            backend=image_config.backend,
            rga_library=_resolve_relative(path.parent, image_config.rga_library),
            allow_cpu_fallback=image_config.allow_cpu_fallback,
            color_space=image_config.color_space,
        )

        rec_config = sections["recording"]
        if isinstance(rec_config.path, str) and rec_config.path.strip():
            sections["recording"] = RecordingConfig(
                enabled=rec_config.enabled,
                path=_resolve_relative(path.parent, rec_config.path),
                codec=rec_config.codec,
                overwrite=rec_config.overwrite,
            )

        log_config = sections["logging"]
        if not isinstance(log_config.directory, str) or not log_config.directory.strip():
            raise ValueError("logging.directory must be a nonempty path")
        sections["logging"] = FlightLoggingConfig(
            enabled=log_config.enabled,
            directory=_resolve_relative(path.parent, log_config.directory),
            sync_interval_s=log_config.sync_interval_s,
        )

        config = cls(**sections, vehicle_profile=resolved_profile, **raw)
        config.validate()
        return config

    def validate(self):
        hw = self.hardware
        if hw.platform not in _PLATFORM_ALLOWED_MASKS:
            raise ValueError(f"hardware.platform must be one of {sorted(_PLATFORM_ALLOWED_MASKS)}")
        allowed_masks = _PLATFORM_ALLOWED_MASKS[hw.platform]
        if hw.tracker_z_core_mask not in allowed_masks:
            raise ValueError(
                f"hardware.tracker_z_core_mask={hw.tracker_z_core_mask!r} is unsupported on {hw.platform} "
                f"(allowed: {allowed_masks})"
            )
        if hw.tracker_x_core_mask not in allowed_masks:
            raise ValueError(
                f"hardware.tracker_x_core_mask={hw.tracker_x_core_mask!r} is unsupported on {hw.platform} "
                f"(allowed: {allowed_masks})"
            )
        if type(hw.detector_tpes) is not int or not 1 <= hw.detector_tpes <= 6:
            raise ValueError("hardware.detector_tpes must be an integer between 1 and 6")
        if not isinstance(hw.detector_core_masks, tuple):
            raise ValueError("hardware.detector_core_masks must be a sequence of core masks")
        for mask in hw.detector_core_masks:
            if mask not in allowed_masks:
                raise ValueError(
                    f"hardware.detector_core_masks contains {mask!r} which is unsupported on {hw.platform}"
                )
        if hw.tracker_even not in (0, 1) or type(hw.tracker_even) is bool:
            raise ValueError("hardware.tracker_even must be 0 (127/255) or 1 (128/256)")
        if type(hw.tracker_exemplar_size) is not int or hw.tracker_exemplar_size < 0:
            raise ValueError("hardware.tracker_exemplar_size must be a nonnegative integer")
        if type(hw.tracker_input_rgb) is not bool:
            raise ValueError("hardware.tracker_input_rgb must be a JSON boolean")
        if type(hw.tracker_input_uint8) is not bool:
            raise ValueError("hardware.tracker_input_uint8 must be a JSON boolean")
        if type(hw.emit_debug_crops) is not bool:
            raise ValueError("hardware.emit_debug_crops must be a JSON boolean")

        if self.image_processing.backend not in ("cpu", "pillow", "rga"):
            raise ValueError("image_processing.backend must be cpu, pillow, or rga (OpenCV is disabled)")
        if type(self.image_processing.allow_cpu_fallback) is not bool:
            raise ValueError("image_processing.allow_cpu_fallback must be a JSON boolean")
        if self.image_processing.color_space not in ("bt601_limited", "bt601_full", "bt709_limited"):
            raise ValueError("Unsupported image_processing.color_space")
        if not isinstance(self.image_processing.rga_library, str) or not self.image_processing.rga_library.strip():
            raise ValueError("image_processing.rga_library must be a nonempty path")

        if type(self.recording.enabled) is not bool:
            raise ValueError("recording.enabled must be a JSON boolean")
        if type(self.recording.overwrite) is not bool:
            raise ValueError("recording.overwrite must be a JSON boolean")
        if self.recording.codec not in ("h264", "h265"):
            raise ValueError("recording.codec must be h264 or h265")
        if self.recording.enabled:
            if not isinstance(self.recording.path, str) or not self.recording.path.strip():
                raise ValueError("recording.path must be a nonempty .mp4 path when recording is enabled")
            if Path(self.recording.path).suffix.lower() != ".mp4":
                raise ValueError("recording.path must end with .mp4")

        if type(self.preview.enabled) is not bool:
            raise ValueError("preview.enabled must be a JSON boolean")
        if not isinstance(self.preview.host, str) or not self.preview.host.strip():
            raise ValueError("preview.host must be a nonempty host string")
        if type(self.preview.port) is not int or not 1 <= self.preview.port <= 65535:
            raise ValueError("preview.port must be between 1 and 65535")
        if type(self.preview.jpeg_quality) is not int or not 1 <= self.preview.jpeg_quality <= 95:
            raise ValueError("preview.jpeg_quality must be between 1 and 95")

        if self.camera.pixel_format not in ("UYVY", "YUYV", "NV12"):
            raise ValueError("camera.pixel_format must be UYVY, YUYV, or NV12")
        if type(self.camera.buffer_count) is not int or not 2 <= self.camera.buffer_count <= 16:
            raise ValueError("camera.buffer_count must be between 2 and 16")
        if type(self.camera.read_timeout_ms) is not int or not 1 <= self.camera.read_timeout_ms <= 10000:
            raise ValueError("camera.read_timeout_ms must be between 1 and 10000")

        if type(self.tracker_guard.enabled) is not bool:
            raise ValueError("tracker_guard.enabled must be a JSON boolean")
        for item in fields(TrackerGuardConfig):
            if item.name == "enabled":
                continue
            value = getattr(self.tracker_guard, item.name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"tracker_guard.{item.name} must be a positive finite number")
        if self.tracker_guard.size_slack < 1 or self.tracker_guard.aspect_slack < 1:
            raise ValueError("tracker_guard size_slack and aspect_slack must be at least 1")
        if not 0.7 <= self.tracker_guard.min_confidence <= 1:
            raise ValueError("tracker_guard.min_confidence must be in [0.7, 1]")
        if (
            all(type(v) is int and v > 0 for v in (self.video.width, self.video.height))
            and self.tracker_guard.edge_margin_px >= min(self.video.width, self.video.height) / 2
        ):
            raise ValueError("tracker_guard.edge_margin_px leaves no visible frame interior")

        tp = self.tracker_policy
        for flag_name in (
            "peak_separation_enabled",
            "template_memory_enabled",
            "log_box_filter_enabled",
            "spiral_recovery_enabled",
        ):
            if type(getattr(tp, flag_name)) is not bool:
                raise ValueError(f"tracker_policy.{flag_name} must be a JSON boolean")
        for num_name in (
            "min_peak_separation",
            "ambiguous_peak_separation",
            "recovery_min_anchor_similarity",
            "template_ema_alpha",
            "local_recovery_s",
            "scale_jump_ratio",
        ):
            val = getattr(tp, num_name)
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                raise ValueError(f"tracker_policy.{num_name} must be a finite number")
        if not 0.0 <= tp.min_peak_separation <= 1.0:
            raise ValueError("tracker_policy.min_peak_separation must be in [0, 1]")
        if not 0.0 <= tp.ambiguous_peak_separation <= 1.0:
            raise ValueError("tracker_policy.ambiguous_peak_separation must be in [0, 1]")
        if tp.ambiguous_peak_separation < tp.min_peak_separation:
            raise ValueError(
                "tracker_policy.ambiguous_peak_separation must be >= min_peak_separation"
            )
        if not -1.0 <= tp.recovery_min_anchor_similarity <= 1.0:
            raise ValueError("tracker_policy.recovery_min_anchor_similarity must be in [-1, 1]")
        if not 0.0 < tp.template_ema_alpha <= 1.0:
            raise ValueError("tracker_policy.template_ema_alpha must be in (0, 1]")
        if type(tp.template_stable_streak) is not int or tp.template_stable_streak < 1:
            raise ValueError("tracker_policy.template_stable_streak must be an integer >= 1")
        if type(tp.template_update_interval) is not int or tp.template_update_interval < 1:
            raise ValueError("tracker_policy.template_update_interval must be an integer >= 1")
        if tp.local_recovery_s < 0.0:
            raise ValueError("tracker_policy.local_recovery_s must be >= 0")
        if type(tp.reacquisition_confirmations) is not int or not 1 <= tp.reacquisition_confirmations <= 10:
            raise ValueError("tracker_policy.reacquisition_confirmations must be an integer in [1, 10]")
        if tp.scale_jump_ratio <= 1.0:
            raise ValueError("tracker_policy.scale_jump_ratio must be > 1.0")

        if type(self.logging.enabled) is not bool:
            raise ValueError("logging.enabled must be a JSON boolean")
        if not isinstance(self.logging.directory, str) or not self.logging.directory.strip():
            raise ValueError("logging.directory must be a nonempty path")
        if (
            isinstance(self.logging.sync_interval_s, bool)
            or not isinstance(self.logging.sync_interval_s, (int, float))
            or not math.isfinite(self.logging.sync_interval_s)
            or self.logging.sync_interval_s <= 0
        ):
            raise ValueError("logging.sync_interval_s must be a positive finite number")

        if type(self.static_debug) is not bool:
            raise ValueError("static_debug must be a JSON boolean (true or false)")
        if self.ptz.type not in ("none", "analog_zoom"):
            raise ValueError("ptz.type must be none or analog_zoom")
        if not isinstance(self.ptz.device, str) or not self.ptz.device.strip():
            raise ValueError("ptz.device must be a nonempty serial port path")
        if type(self.ptz.baud) is not int or self.ptz.baud <= 0:
            raise ValueError("ptz.baud must be a positive integer")
        if type(self.ptz.address) is not int or not 1 <= self.ptz.address <= 255:
            raise ValueError("ptz.address must be an integer from 1 to 255")
        if (
            isinstance(self.ptz.command_timeout_s, bool)
            or not isinstance(self.ptz.command_timeout_s, (int, float))
            or not math.isfinite(self.ptz.command_timeout_s)
            or self.ptz.command_timeout_s <= 0
        ):
            raise ValueError("ptz.command_timeout_s must be a positive finite number")
        if self.ptz.type != "none" and self.ptz.device == self.mavlink.device:
            raise ValueError("PTZ camera and MAVLink must use separate serial ports")

        for section in (self.camera, self.video, self.mavlink):
            for item in fields(section):
                value = getattr(section, item.name)
                if item.name in ("device", "timestamp_source", "pixel_format"):
                    continue
                if type(value) is not int or value <= 0:
                    raise ValueError(f"{type(section).__name__}.{item.name} must be a positive integer")

        if isinstance(self.camera.device, bool) or not (
            (isinstance(self.camera.device, int) and self.camera.device >= 0)
            or (isinstance(self.camera.device, str) and bool(self.camera.device.strip()))
        ):
            raise ValueError("camera.device must be a nonnegative integer or a nonempty device/video/UDP path")

        if self.video.width < 64 or self.video.height < 64 or self.video.width % 2 or self.video.height % 2:
            raise ValueError("video dimensions must be even integers of at least 64 pixels")

        if self.image_processing.backend == "rga":
            if self.camera.width % 2 or self.camera.height % 2:
                raise ValueError("RGA capture requires even camera dimensions")
            if self.video.width % 4 or self.video.height % 2:
                raise ValueError("RGA NV12 streaming requires video width divisible by 4 and even height")
            if hw.platform == "rk3576" and (
                max(self.camera.width, self.camera.height) > 4096
                or max(self.video.width, self.video.height) > 4096
            ):
                raise ValueError("RK3576 RGA2 supports dimensions up to 4096x4096")

        if self.camera.timestamp_source not in ("monotonic", "hardware_monotonic"):
            raise ValueError("camera.timestamp_source must be monotonic or hardware_monotonic")
        for name in ("stable_frame_threshold", "attitude_history_size"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("video_port", "detection_port", "listen_port"):
            value = getattr(self.network, name)
            if type(value) is not int or not 1 <= value <= 65535:
                raise ValueError(f"network.{name} must be between 1 and 65535")
        for value in (self.network.remote_host, self.network.listen_host, self.mavlink.device):
            if not isinstance(value, str) or not value.strip():
                raise ValueError("Network hosts and MAVLink device must be nonempty strings")
        if not isinstance(self.network.heartbeat_message, str):
            raise ValueError("network.heartbeat_message must be a string")

        pn = self.pn_guidance
        for num_name in (
            "n_lat",
            "n_vert",
            "base_acceleration",
            "sprint_acceleration",
            "max_a_lon_rate",
            "max_a_z_rate",
            "max_a_lat",
            "max_a_lon",
            "max_a_z",
        ):
            val = getattr(pn, num_name)
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val <= 0:
                raise ValueError(f"pn_guidance.{num_name} must be a positive finite number")
        if (
            isinstance(pn.drag_coeff, bool)
            or not isinstance(pn.drag_coeff, (int, float))
            or not math.isfinite(pn.drag_coeff)
            or pn.drag_coeff < 0
        ):
            raise ValueError("pn_guidance.drag_coeff must be a nonnegative finite number")
        if (
            isinstance(pn.min_a_z, bool)
            or not isinstance(pn.min_a_z, (int, float))
            or not math.isfinite(pn.min_a_z)
            or pn.min_a_z >= pn.max_a_z
        ):
            raise ValueError("pn_guidance.min_a_z must be finite and < pn_guidance.max_a_z")

        ctrl = self.controller
        for num_name in (
            "max_roll_rate",
            "max_pitch_rate",
            "max_yaw_rate",
            "min_thrust_coeff",
            "roll_smooth_tau_s",
            "pitch_smooth_tau_s",
            "yaw_smooth_tau_s",
        ):
            val = getattr(ctrl, num_name)
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val <= 0:
                raise ValueError(f"controller.{num_name} must be a positive finite number")
        if (
            isinstance(ctrl.hover_throttle, bool)
            or not isinstance(ctrl.hover_throttle, (int, float))
            or not math.isfinite(ctrl.hover_throttle)
            or not 0.05 <= ctrl.hover_throttle <= 0.85
        ):
            raise ValueError("controller.hover_throttle must be in [0.05, 0.85]")
        if (
            isinstance(ctrl.thst_expo, bool)
            or not isinstance(ctrl.thst_expo, (int, float))
            or not math.isfinite(ctrl.thst_expo)
            or not 0.0 <= ctrl.thst_expo <= 1.0
        ):
            raise ValueError("controller.thst_expo must be in [0.0, 1.0]")
        if (
            isinstance(ctrl.tilt_limit_deg, bool)
            or not isinstance(ctrl.tilt_limit_deg, (int, float))
            or not math.isfinite(ctrl.tilt_limit_deg)
            or not 5.0 <= ctrl.tilt_limit_deg <= 65.0
        ):
            raise ValueError("controller.tilt_limit_deg must be in [5.0, 65.0]")
        if (
            isinstance(ctrl.max_thrust, bool)
            or not isinstance(ctrl.max_thrust, (int, float))
            or not math.isfinite(ctrl.max_thrust)
            or not ctrl.hover_throttle < ctrl.max_thrust <= 1.0
        ):
            raise ValueError("controller.max_thrust must be in (hover_throttle, 1.0]")
        if ctrl.thrust_gain_da_z_du is not None:
            if (
                isinstance(ctrl.thrust_gain_da_z_du, bool)
                or not isinstance(ctrl.thrust_gain_da_z_du, (int, float))
                or not math.isfinite(ctrl.thrust_gain_da_z_du)
                or ctrl.thrust_gain_da_z_du <= 0
            ):
                raise ValueError("controller.thrust_gain_da_z_du must be positive finite or null")
        if (
            isinstance(ctrl.camera_pitch_deg, bool)
            or not isinstance(ctrl.camera_pitch_deg, (int, float))
            or not math.isfinite(ctrl.camera_pitch_deg)
            or not -45.0 <= ctrl.camera_pitch_deg <= 60.0
        ):
            raise ValueError("controller.camera_pitch_deg must be in [-45.0, 60.0]")
        if type(ctrl.fov_pitch_guard_enabled) is not bool:
            raise ValueError("controller.fov_pitch_guard_enabled must be a JSON boolean")
        if (
            isinstance(ctrl.fov_top_margin_px, bool)
            or not isinstance(ctrl.fov_top_margin_px, (int, float))
            or not math.isfinite(ctrl.fov_top_margin_px)
            or ctrl.fov_top_margin_px < 0.0
        ):
            raise ValueError("controller.fov_top_margin_px must be a nonnegative finite number")

    def missing_assets(self):
        missing = [
            getattr(self.models, item.name)
            for item in fields(ModelConfig)
            if not Path(getattr(self.models, item.name)).is_file()
        ]
        if self.vehicle_profile and not Path(self.vehicle_profile).is_file():
            missing.append(self.vehicle_profile)
        if self.image_processing.backend == "rga" and not Path(self.image_processing.rga_library).is_file():
            missing.append(self.image_processing.rga_library)
        return missing

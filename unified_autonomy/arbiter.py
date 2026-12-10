"""Single-Writer MAVLink FlightCommandArbiter with bumpless handoff and 200ms watchdog."""
from __future__ import annotations

import math
from typing import Dict, Optional

from unified_autonomy.config import ArbiterConfig
from unified_autonomy.types import (
    ArbiterOutput,
    AttitudeThrustSetpoint,
    ControlSlot,
    EkfTelemetry,
    MavlinkCommandType,
    TrajectorySetpoint,
)


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


class FlightCommandArbiter:
    """Exclusive owner of MAVLink setpoint dispatch to ArduCopter.

    Guarantees:
    1. Trajectory adapter (SET_POSITION_TARGET_LOCAL_NED) and LightTrack/PN
       (SET_ATTITUDE_TARGET) can NEVER write concurrently.
    2. Switching active slot emits a bumpless sync snapshot (hover_thrust, attitude, vel).
    3. If the active controller stops sending valid setpoints for > watchdog_timeout_s
       (default 200 ms), automatically falls back to SAFE_HOLD.
    """

    def __init__(self, cfg: Optional[ArbiterConfig] = None) -> None:
        self.cfg = cfg or ArbiterConfig()
        self.active_slot: ControlSlot = ControlSlot.IDLE
        self._last_traj: Optional[TrajectorySetpoint] = None
        self._last_pn: Optional[AttitudeThrustSetpoint] = None
        self._slot_switched_at: float = 0.0
        self._pending_bumpless_sync: Optional[Dict[str, float]] = None

    def select_slot(
        self, slot: ControlSlot, now: float, ekf: Optional[EkfTelemetry] = None
    ) -> Optional[Dict[str, float]]:
        if slot == self.active_slot:
            return None
        self.active_slot = slot
        self._slot_switched_at = now
        if ekf is not None:
            hover = _clamp(
                ekf.hover_thrust if math.isfinite(ekf.hover_thrust) else self.cfg.default_hover_thrust,
                self.cfg.min_thrust,
                self.cfg.max_thrust,
            )
            sync = {
                "hover_thrust": hover,
                "roll_rad": ekf.roll_rad if math.isfinite(ekf.roll_rad) else 0.0,
                "pitch_rad": ekf.pitch_rad if math.isfinite(ekf.pitch_rad) else 0.0,
                "yaw_rad": ekf.yaw_rad if math.isfinite(ekf.yaw_rad) else 0.0,
                "vx": ekf.velocity.x if ekf.velocity.is_finite() else 0.0,
                "vy": ekf.velocity.y if ekf.velocity.is_finite() else 0.0,
                "vz": ekf.velocity.z if ekf.velocity.is_finite() else 0.0,
            }
            self._pending_bumpless_sync = sync
            return sync
        self._pending_bumpless_sync = None
        return None

    def submit_trajectory(self, sp: TrajectorySetpoint) -> None:
        if sp.position.is_finite() and sp.velocity.is_finite() and sp.acceleration.is_finite():
            self._last_traj = sp

    def submit_pn_attitude(self, sp: AttitudeThrustSetpoint) -> None:
        if (
            math.isfinite(sp.roll_rad)
            and math.isfinite(sp.pitch_rad)
            and math.isfinite(sp.yaw_rate_rad_s)
            and math.isfinite(sp.thrust)
        ):
            self._last_pn = sp

    def _safe_hold_output(
        self, now: float, ekf: EkfTelemetry, watchdog_tripped: bool
    ) -> ArbiterOutput:
        sync = self._pending_bumpless_sync
        self._pending_bumpless_sync = None
        return ArbiterOutput(
            timestamp=now,
            active_slot=ControlSlot.SAFE_HOLD if watchdog_tripped else self.active_slot,
            command_type=MavlinkCommandType.SAFE_HOLD_NED,
            watchdog_tripped=watchdog_tripped,
            payload={
                "x": ekf.position.x if ekf.position.is_finite() else 0.0,
                "y": ekf.position.y if ekf.position.is_finite() else 0.0,
                "z": ekf.position.z if ekf.position.is_finite() else 0.0,
                "vx": 0.0,
                "vy": 0.0,
                "vz": 0.0,
                "yaw_rad": ekf.yaw_rad if math.isfinite(ekf.yaw_rad) else 0.0,
            },
            bumpless_sync=sync,
        )

    def dispatch(self, now: float, ekf: EkfTelemetry) -> ArbiterOutput:
        sync = self._pending_bumpless_sync
        self._pending_bumpless_sync = None

        if self.active_slot in (ControlSlot.IDLE, ControlSlot.SAFE_HOLD):
            return self._safe_hold_output(now, ekf, watchdog_tripped=False)

        if self.active_slot == ControlSlot.TRAJECTORY:
            sp = self._last_traj
            if sp is None or (now - sp.timestamp) > self.cfg.watchdog_timeout_s:
                return self._safe_hold_output(now, ekf, watchdog_tripped=True)
            return ArbiterOutput(
                timestamp=now,
                active_slot=ControlSlot.TRAJECTORY,
                command_type=MavlinkCommandType.POSITION_TARGET_LOCAL_NED,
                watchdog_tripped=False,
                payload={
                    "x": sp.position.x,
                    "y": sp.position.y,
                    "z": sp.position.z,
                    "vx": sp.velocity.x,
                    "vy": sp.velocity.y,
                    "vz": sp.velocity.z,
                    "ax": sp.acceleration.x,
                    "ay": sp.acceleration.y,
                    "az": sp.acceleration.z,
                    "yaw_rad": sp.yaw_rad if math.isfinite(sp.yaw_rad) else ekf.yaw_rad,
                    "safety_scale": _clamp(sp.safety_scale, 0.0, 1.0),
                },
                bumpless_sync=sync,
            )

        if self.active_slot == ControlSlot.PN_TERMINAL:
            sp = self._last_pn
            if sp is None or (now - sp.timestamp) > self.cfg.watchdog_timeout_s:
                return self._safe_hold_output(now, ekf, watchdog_tripped=True)
            return ArbiterOutput(
                timestamp=now,
                active_slot=ControlSlot.PN_TERMINAL,
                command_type=MavlinkCommandType.ATTITUDE_TARGET,
                watchdog_tripped=False,
                payload={
                    "roll_rad": _clamp(sp.roll_rad, -self.cfg.max_roll_rad, self.cfg.max_roll_rad),
                    "pitch_rad": _clamp(
                        sp.pitch_rad, -self.cfg.max_pitch_rad, self.cfg.max_pitch_rad
                    ),
                    "yaw_rate_rad_s": sp.yaw_rate_rad_s,
                    "thrust": _clamp(sp.thrust, self.cfg.min_thrust, self.cfg.max_thrust),
                },
                bumpless_sync=sync,
            )

        return self._safe_hold_output(now, ekf, watchdog_tripped=True)

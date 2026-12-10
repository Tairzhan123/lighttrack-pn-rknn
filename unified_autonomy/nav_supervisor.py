"""Orthogonal Navigation Supervisor FSM for ArduCopter EKF3 (GNSS <-> No-GNSS)."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List, Optional, Tuple

from unified_autonomy.config import NavigationConfig
from unified_autonomy.types import (
    EkfSourceSet,
    EkfTelemetry,
    GnssMeasurement,
    NavState,
    OpticalFlowMeasurement,
    Vec3,
    VisionPositionEstimateMsg,
    WildNavFix,
)


@dataclass(frozen=True)
class NavigationStepOutput:
    nav_state: NavState
    ekf_source_set: EkfSourceSet
    ekf_source_changed: bool
    vision_estimate: Optional[VisionPositionEstimateMsg]
    spoofing_detected: bool
    jamming_detected: bool
    reason: str


class NavigationSupervisorFSM:
    """Supervises GNSS integrity and fuses Optical Flow + IMU + WildNav in GNSS-denied zones.

    - Detects jamming (satellites, HDOP, timeout) AND spoofing (GPS vs OptFlow velocity
      divergence, position jump, GPS vs WildNav mismatch).
    - Gates WildNav fixes with 4-DoF scale/inlier bounds + Mahalanobis innovation test.
    - Commands ArduCopter EKF3 source sets (SRC1 GPS, SRC2 OptFlow+WildNav, SRC3 OptFlow DR)
      with asymmetric hysteresis (fast failover, slow verified recovery).
    """

    def __init__(self, cfg: Optional[NavigationConfig] = None) -> None:
        self.cfg = cfg or NavigationConfig()
        self.state: NavState = NavState.NAV_GNSS_PRIMARY
        self.ekf_source: EkfSourceSet = EkfSourceSet.SRC1_GPS

        self._last_gnss_pos: Optional[Vec3] = None
        self._last_gnss_ts: Optional[float] = None
        self._fault_since: Optional[float] = None
        self._clean_since: Optional[float] = None
        self._optflow_bad_since: Optional[float] = None
        self._last_valid_wildnav_ts: Optional[float] = None
        self._last_valid_wildnav_pos: Optional[Vec3] = None
        self._consecutive_wildnav_fixes: int = 0
        self.transition_log: List[Tuple[float, NavState, NavState, str]] = []

    def _source_for_state(self, state: NavState) -> EkfSourceSet:
        if state in (NavState.NAV_GNSS_PRIMARY, NavState.NAV_GNSS_SUSPECT):
            return EkfSourceSet.SRC1_GPS
        if state == NavState.NAV_MAP_AIDED:
            return EkfSourceSet.SRC2_OPTFLOW_EXTNAV
        return EkfSourceSet.SRC3_OPTFLOW_DR

    def _transition(self, now: float, new_state: NavState, reason: str) -> None:
        if new_state == self.state:
            return
        self.transition_log.append((now, self.state, new_state, reason))
        self.state = new_state

    def evaluate_wildnav_fix(
        self, fix: Optional[WildNavFix], ekf: EkfTelemetry
    ) -> Optional[VisionPositionEstimateMsg]:
        """Validate a WildNav match and compute dynamic covariance + Mahalanobis gate."""
        if fix is None or not fix.valid:
            return None
        if not fix.position.is_finite() or not ekf.position.is_finite():
            return None
        if fix.inliers < self.cfg.wildnav_min_inliers:
            return None
        if not (self.cfg.wildnav_scale_min <= fix.scale_ratio <= self.cfg.wildnav_scale_max):
            return None

        # Dynamic measurement sigma (scales inversely with inliers, clamped sensibly).
        inlier_factor = 50.0 / max(float(fix.inliers), float(self.cfg.wildnav_min_inliers))
        reproj_factor = max(1.0, float(fix.reprojection_err_px) / 1.5)
        sigma_xy = max(
            5.0, min(35.0, self.cfg.wildnav_base_sigma_m * inlier_factor * reproj_factor)
        )

        # Innovation gating against EKF pose + EKF position uncertainty.
        dx = fix.position.x - ekf.position.x
        dy = fix.position.y - ekf.position.y
        ekf_var = max(1.0, ekf.pos_std_xy_m) ** 2
        meas_var = sigma_xy ** 2
        s_var = ekf_var + meas_var
        mahalanobis_sq = (dx * dx + dy * dy) / s_var
        if mahalanobis_sq > self.cfg.wildnav_mahalanobis_chi2:
            return None

        return VisionPositionEstimateMsg(
            timestamp=fix.timestamp,
            position=fix.position,
            sigma_xy_m=sigma_xy,
            mahalanobis_sq=mahalanobis_sq,
        )

    def _check_gnss_health(
        self,
        now: float,
        gnss: Optional[GnssMeasurement],
        optflow: Optional[OpticalFlowMeasurement],
        ekf: EkfTelemetry,
    ) -> Tuple[bool, bool, str]:
        """Returns (jamming_detected, spoofing_detected, reason)."""
        if gnss is None or not gnss.valid:
            return True, False, "gnss_missing_or_invalid"
        if (now - gnss.timestamp) > self.cfg.gps_timeout_s:
            return True, False, "gnss_timeout"
        if not gnss.position.is_finite() or not gnss.velocity.is_finite():
            return True, False, "gnss_non_finite"
        if gnss.satellites < self.cfg.min_satellites:
            return True, False, f"low_satellites({gnss.satellites})"
        if gnss.hdop > self.cfg.max_hdop:
            return True, False, f"high_hdop({gnss.hdop:.2f})"

        # Anti-spoof check 1: sudden GPS position teleportation between consecutive ticks.
        if self._last_gnss_pos is not None and self._last_gnss_ts is not None:
            dt = max(1e-3, gnss.timestamp - self._last_gnss_ts)
            if dt <= 2.0:
                jump = gnss.position.distance_xy(self._last_gnss_pos)
                max_phys = max(self.cfg.spoof_pos_jump_m, 35.0 * dt)
                if jump > max_phys:
                    return False, True, f"gnss_pos_jump({jump:.1f}m)"

        # Anti-spoof check 2: GPS velocity vs Optical Flow velocity consistency.
        if (
            optflow is not None
            and optflow.quality >= self.cfg.optflow_min_quality
            and optflow.velocity.is_finite()
        ):
            vel_diff = math.hypot(
                gnss.velocity.x - optflow.velocity.x,
                gnss.velocity.y - optflow.velocity.y,
            )
            if vel_diff > self.cfg.spoof_vel_diff_mps:
                return False, True, f"gps_optflow_vel_div({vel_diff:.2f}m/s)"

        # Anti-spoof check 3: GPS position vs recent verified WildNav visual fix.
        if (
            self._last_valid_wildnav_pos is not None
            and self._last_valid_wildnav_ts is not None
            and (now - self._last_valid_wildnav_ts) <= self.cfg.wildnav_stale_timeout_s
        ):
            wn_diff = gnss.position.distance_xy(self._last_valid_wildnav_pos)
            if wn_diff > self.cfg.spoof_wildnav_diff_m:
                return False, True, f"gps_wildnav_div({wn_diff:.1f}m)"

        return False, False, "gnss_ok"

    def _gnss_recovery_verified(
        self,
        gnss: Optional[GnssMeasurement],
        optflow: Optional[OpticalFlowMeasurement],
        ekf: EkfTelemetry,
    ) -> bool:
        if gnss is None or not gnss.valid:
            return False
        if (
            optflow is not None
            and optflow.quality >= self.cfg.optflow_min_quality
            and optflow.velocity.is_finite()
        ):
            vel_diff = math.hypot(
                gnss.velocity.x - optflow.velocity.x,
                gnss.velocity.y - optflow.velocity.y,
            )
            if vel_diff > self.cfg.gnss_recovery_vel_diff_mps:
                return False
        if self.state == NavState.NAV_MAP_AIDED:
            pos_diff = gnss.position.distance_xy(ekf.position)
            if pos_diff > self.cfg.gnss_recovery_pos_diff_m:
                return False
        return True

    def step(
        self,
        now: float,
        ekf: EkfTelemetry,
        gnss: Optional[GnssMeasurement],
        optflow: Optional[OpticalFlowMeasurement],
        wildnav_fix: Optional[WildNavFix] = None,
    ) -> NavigationStepOutput:
        vision_msg = self.evaluate_wildnav_fix(wildnav_fix, ekf)
        if vision_msg is not None:
            self._last_valid_wildnav_ts = now
            self._last_valid_wildnav_pos = vision_msg.position
            self._consecutive_wildnav_fixes += 1
        elif wildnav_fix is not None and not wildnav_fix.valid:
            self._consecutive_wildnav_fixes = 0

        jamming, spoofing, reason = self._check_gnss_health(now, gnss, optflow, ekf)
        gnss_bad = jamming or spoofing

        # Track last raw GNSS sample AFTER jump check.
        if gnss is not None and gnss.valid and gnss.position.is_finite():
            if self._last_gnss_ts is None or gnss.timestamp > self._last_gnss_ts:
                self._last_gnss_pos = gnss.position
                self._last_gnss_ts = gnss.timestamp

        # Track Optical Flow health.
        optflow_ok = (
            optflow is not None
            and optflow.quality >= self.cfg.optflow_min_quality
            and optflow.range_valid
            and optflow.velocity.is_finite()
        )
        if optflow_ok:
            self._optflow_bad_since = None
        elif self._optflow_bad_since is None:
            self._optflow_bad_since = now

        wildnav_fresh = (
            self._last_valid_wildnav_ts is not None
            and (now - self._last_valid_wildnav_ts) <= self.cfg.wildnav_stale_timeout_s
        )

        # State transitions.
        if self.state == NavState.NAV_GNSS_PRIMARY:
            if gnss_bad:
                self._fault_since = now
                self._clean_since = None
                self._transition(now, NavState.NAV_GNSS_SUSPECT, reason)
        elif self.state == NavState.NAV_GNSS_SUSPECT:
            if gnss_bad:
                self._clean_since = None
                if self._fault_since is None:
                    self._fault_since = now
                if (now - self._fault_since) >= self.cfg.suspect_to_denied_s:
                    target = (
                        NavState.NAV_MAP_AIDED
                        if wildnav_fresh
                        else NavState.NAV_DEAD_RECKONING
                    )
                    self._transition(now, target, f"confirmed_{reason}")
            else:
                if self._clean_since is None:
                    self._clean_since = now
                if (now - self._clean_since) >= self.cfg.suspect_to_gnss_s:
                    self._fault_since = None
                    self._transition(now, NavState.NAV_GNSS_PRIMARY, "gnss_recovered_fast")
        elif self.state == NavState.NAV_MAP_AIDED:
            if not gnss_bad and self._gnss_recovery_verified(gnss, optflow, ekf):
                if self._clean_since is None:
                    self._clean_since = now
                if (now - self._clean_since) >= self.cfg.gnss_recovery_clean_s:
                    self._fault_since = None
                    self._transition(now, NavState.NAV_GNSS_PRIMARY, "gnss_verified_recovery")
            else:
                self._clean_since = None
                if not wildnav_fresh:
                    self._consecutive_wildnav_fixes = 0
                    self._transition(now, NavState.NAV_DEAD_RECKONING, "wildnav_stale")
        elif self.state == NavState.NAV_DEAD_RECKONING:
            if not gnss_bad and self._gnss_recovery_verified(gnss, optflow, ekf):
                if self._clean_since is None:
                    self._clean_since = now
                if (now - self._clean_since) >= self.cfg.gnss_recovery_clean_s:
                    self._fault_since = None
                    self._transition(now, NavState.NAV_GNSS_PRIMARY, "gnss_verified_recovery")
            else:
                self._clean_since = None
                if (
                    wildnav_fresh
                    and self._consecutive_wildnav_fixes >= self.cfg.wildnav_confirm_fixes
                ):
                    self._transition(now, NavState.NAV_MAP_AIDED, "wildnav_locked")
                elif (
                    self._optflow_bad_since is not None
                    and (now - self._optflow_bad_since) >= self.cfg.optflow_loss_timeout_s
                ):
                    self._transition(now, NavState.NAV_ATTITUDE_ONLY, "optflow_lost")
        elif self.state == NavState.NAV_ATTITUDE_ONLY:
            if optflow_ok:
                self._transition(now, NavState.NAV_DEAD_RECKONING, "optflow_restored")

        new_source = self._source_for_state(self.state)
        source_changed = new_source != self.ekf_source
        self.ekf_source = new_source

        # Only emit VISION_POSITION_ESTIMATE into EKF3 when not in pure GNSS primary
        # (or while verifying / map-aided).
        emit_vision = (
            vision_msg
            if self.state in (NavState.NAV_MAP_AIDED, NavState.NAV_DEAD_RECKONING)
            else None
        )

        return NavigationStepOutput(
            nav_state=self.state,
            ekf_source_set=self.ekf_source,
            ekf_source_changed=source_changed,
            vision_estimate=emit_vision,
            spoofing_detected=spoofing,
            jamming_detected=jamming,
            reason=reason,
        )

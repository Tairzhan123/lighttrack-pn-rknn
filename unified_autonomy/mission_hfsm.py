"""Top-level Mission HFSM and UnifiedAutonomyRuntime orchestrator."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from unified_autonomy.arbiter import FlightCommandArbiter
from unified_autonomy.config import UnifiedConfig
from unified_autonomy.nav_supervisor import NavigationStepOutput, NavigationSupervisorFSM
from unified_autonomy.oa_policy import ObstacleAvoidancePolicySupervisor
from unified_autonomy.swarm_bridge import SwarmMissionBridge
from unified_autonomy.target_acquisition import ConfirmedTarget, TargetAcquisitionPipeline
from unified_autonomy.types import (
    ArbiterOutput,
    AttitudeThrustSetpoint,
    CommsState,
    ControlSlot,
    EkfTelemetry,
    GnssMeasurement,
    LightTrackStatus,
    MissionState,
    MissionTask,
    NavState,
    NpuAllocationDirective,
    OAPolicyDirective,
    OpticalFlowMeasurement,
    TerminalSubState,
    TrajectorySetpoint,
    Vec3,
    WildNavFix,
    YoloDetection,
)


@dataclass(frozen=True)
class RuntimeStepResult:
    timestamp: float
    mission_state: MissionState
    terminal_substate: TerminalSubState
    nav: NavigationStepOutput
    oa_directive: OAPolicyDirective
    npu_directive: NpuAllocationDirective
    arbiter_output: ArbiterOutput
    comms_state: CommsState
    active_task: Optional[MissionTask]
    active_goal: Optional[Vec3]
    confirmed_target: Optional[ConfirmedTarget]
    lighttrack_init_roi: Optional[ConfirmedTarget]


class MissionHFSM:
    """Hierarchical Finite State Machine driving the full drone mission lifecycle."""

    def __init__(
        self,
        drone_id: str,
        cfg: UnifiedConfig,
        swarm: SwarmMissionBridge,
        target_acq: TargetAcquisitionPipeline,
        home_pos: Optional[Vec3] = None,
    ) -> None:
        self.drone_id = drone_id
        self.cfg = cfg
        self.swarm = swarm
        self.target_acq = target_acq
        self.home_pos = home_pos or Vec3(0.0, 0.0, 0.0)

        self.state: MissionState = MissionState.INIT
        self.terminal_substate: TerminalSubState = TerminalSubState.INACTIVE
        self.reattack_count: int = 0
        self.active_target: Optional[ConfirmedTarget] = None
        self.active_target_id: Optional[str] = None
        self.last_target_world_pos: Optional[Vec3] = None

        self._lt_valid_streak: int = 0
        self._lt_lost_since: Optional[float] = None
        self._sector_entered_at: Optional[float] = None
        self._mission_loaded: bool = False
        self.transition_log: List[Tuple[float, MissionState, MissionState, str]] = []

    def load_mission(self, tasks: Sequence[MissionTask]) -> None:
        self.swarm.load_mission_tasks(tasks)
        self._mission_loaded = len(tasks) > 0

    def _transition(self, now: float, new_state: MissionState, reason: str) -> None:
        if new_state == self.state:
            return
        self.transition_log.append((now, self.state, new_state, reason))
        self.state = new_state
        if new_state != MissionState.TERMINAL_TRACK_PN:
            self.terminal_substate = TerminalSubState.INACTIVE
            self._lt_valid_streak = 0
            self._lt_lost_since = None
        if new_state == MissionState.AREA_SEARCH:
            self._sector_entered_at = now

    def desired_control_slot(self) -> ControlSlot:
        if self.state in (
            MissionState.INIT,
            MissionState.PREFLIGHT_SYNC,
            MissionState.SWARM_AUCTION,
            MissionState.IMPACT_DONE,
        ):
            return ControlSlot.IDLE
        if (
            self.state == MissionState.TERMINAL_TRACK_PN
            and self.terminal_substate
            in (TerminalSubState.LT_COORDINATE, TerminalSubState.LT_RECOVERY)
        ):
            return ControlSlot.PN_TERMINAL
        return ControlSlot.TRAJECTORY

    def compute_npu_directive(self, nav_state: NavState) -> NpuAllocationDirective:
        hw = self.cfg.hardware
        in_terminal = self.state == MissionState.TERMINAL_TRACK_PN
        in_search = self.state in (MissionState.AREA_SEARCH, MissionState.TARGET_VERIFY)

        wildnav_enabled = not (in_terminal and hw.pause_wildnav_in_terminal)
        if not wildnav_enabled:
            wildnav_rate = 0.0
        elif nav_state in (NavState.NAV_MAP_AIDED, NavState.NAV_DEAD_RECKONING):
            wildnav_rate = hw.wildnav_denied_hz
        else:
            wildnav_rate = hw.wildnav_antispoof_hz

        return NpuAllocationDirective(
            platform=hw.platform,
            detector_enabled=in_search,
            lighttrack_enabled=in_terminal,
            wildnav_enabled=wildnav_enabled,
            wildnav_rate_hz=wildnav_rate,
            detector_cores=hw.detector_cores,
            lighttrack_cores=(hw.lighttrack_search_core, hw.lighttrack_template_core),
            wildnav_cores=hw.wildnav_cores,
        )

    def active_goal(self) -> Optional[Vec3]:
        transit_alt = self.swarm.transit_altitude_m(
            self.cfg.mission.base_transit_alt_m,
            self.cfg.mission.altitude_layer_step_m,
            self.cfg.mission.altitude_layers,
        )
        if self.state == MissionState.TAKEOFF:
            return Vec3(self.home_pos.x, self.home_pos.y, transit_alt)
        if self.state in (MissionState.TRANSIT_TO_AREA, MissionState.AREA_SEARCH, MissionState.TARGET_VERIFY):
            task = self.swarm.current_task
            if task is not None:
                z = transit_alt if self.state == MissionState.TRANSIT_TO_AREA else task.position.z
                return Vec3(task.position.x, task.position.y, z)
            return None
        if self.state == MissionState.REATTACK_CLIMB:
            anchor = self.last_target_world_pos or (
                self.swarm.current_task.position if self.swarm.current_task else self.home_pos
            )
            return Vec3(anchor.x, anchor.y, self.cfg.mission.reattack_climb_alt_m)
        if self.state in (MissionState.RTB_LAND, MissionState.EMERGENCY_LAND):
            return Vec3(self.home_pos.x, self.home_pos.y, 0.0)
        return None

    def step(
        self,
        now: float,
        ekf: EkfTelemetry,
        nav_state: NavState,
        yolo_detections: Sequence[YoloDetection] = (),
        lighttrack_status: Optional[LightTrackStatus] = None,
        sector_scan_complete: bool = False,
        abort_requested: bool = False,
    ) -> Tuple[Optional[ConfirmedTarget], Optional[ConfirmedTarget]]:
        """Advance MissionHFSM by one tick.

        Returns (confirmed_target_this_tick, lighttrack_init_roi_this_tick).
        """
        mcfg = self.cfg.mission
        confirmed: Optional[ConfirmedTarget] = None
        lt_init_roi: Optional[ConfirmedTarget] = None

        # Global emergency / battery guards.
        if self.state not in (
            MissionState.IMPACT_DONE,
            MissionState.EMERGENCY_LAND,
            MissionState.INIT,
        ):
            if not ekf.ekf_healthy:
                self._transition(now, MissionState.EMERGENCY_LAND, "ekf_unhealthy")
                return None, None
            if ekf.battery_pct <= mcfg.critical_battery_land_pct:
                self._transition(now, MissionState.EMERGENCY_LAND, "critical_battery")
                return None, None
            if (
                nav_state == NavState.NAV_ATTITUDE_ONLY
                and self.state != MissionState.TERMINAL_TRACK_PN
                and ekf.battery_pct <= mcfg.low_battery_rtb_pct
            ):
                self._transition(now, MissionState.EMERGENCY_LAND, "attitude_only_low_batt")
                return None, None

        if (
            abort_requested
            and self.state
            not in (
                MissionState.IMPACT_DONE,
                MissionState.EMERGENCY_LAND,
                MissionState.RTB_LAND,
            )
        ):
            self._transition(now, MissionState.RTB_LAND, "operator_abort")
            return None, None

        if (
            ekf.battery_pct <= mcfg.low_battery_rtb_pct
            and self.state
            in (
                MissionState.TRANSIT_TO_AREA,
                MissionState.AREA_SEARCH,
                MissionState.TARGET_VERIFY,
                MissionState.REATTACK_CLIMB,
            )
        ):
            self._transition(now, MissionState.RTB_LAND, "low_battery_rtb")
            return None, None

        # State-specific logic.
        if self.state == MissionState.INIT:
            if ekf.sensors_ready and ekf.ekf_healthy and ekf.rknn_ready:
                self._transition(now, MissionState.PREFLIGHT_SYNC, "preflight_checks_ok")

        elif self.state == MissionState.PREFLIGHT_SYNC:
            if self._mission_loaded:
                self._transition(now, MissionState.SWARM_AUCTION, "mission_loaded")

        elif self.state == MissionState.SWARM_AUCTION:
            self.swarm.step_allocation(now, ekf.position, ekf.battery_pct)
            if self.swarm.is_converged:
                if self.swarm.current_task is not None:
                    self._transition(now, MissionState.TAKEOFF, "cbba_converged")
                else:
                    self._transition(now, MissionState.RTB_LAND, "no_tasks_assigned")

        elif self.state == MissionState.TAKEOFF:
            transit_alt = self.swarm.transit_altitude_m(
                mcfg.base_transit_alt_m, mcfg.altitude_layer_step_m, mcfg.altitude_layers
            )
            if ekf.position.z >= transit_alt - 1.5:
                self._transition(now, MissionState.TRANSIT_TO_AREA, "reached_transit_layer")

        elif self.state == MissionState.TRANSIT_TO_AREA:
            self.swarm.step_allocation(now, ekf.position, ekf.battery_pct)
            task = self.swarm.current_task
            if task is None:
                self._transition(now, MissionState.RTB_LAND, "all_tasks_completed")
            elif ekf.position.distance_xy(task.position) <= mcfg.sector_arrival_radius_m:
                self.target_acq.reset()
                self._transition(now, MissionState.AREA_SEARCH, f"arrived_{task.task_id}")

        elif self.state in (MissionState.AREA_SEARCH, MissionState.TARGET_VERIFY):
            self.swarm.step_allocation(now, ekf.position, ekf.battery_pct)
            claimed_others = self.swarm.claimed_positions_by_others()
            confirmed = self.target_acq.update(now, yolo_detections, claimed_others)

            if confirmed is not None:
                target_id = f"tgt_{self.drone_id}_{int(now * 10)}"
                if self.swarm.try_claim_target(target_id, confirmed.world_pos, now):
                    self.active_target = confirmed
                    self.active_target_id = target_id
                    if confirmed.world_pos is not None:
                        self.last_target_world_pos = confirmed.world_pos
                    lt_init_roi = confirmed
                    self._transition(now, MissionState.TERMINAL_TRACK_PN, "yolo_confirmed_and_claimed")
                    self.terminal_substate = TerminalSubState.LT_INIT
                    self._lt_valid_streak = 0
                    self._lt_lost_since = None
                else:
                    self.target_acq.reset()
                    self._transition(now, MissionState.AREA_SEARCH, "target_already_claimed")
            elif self.target_acq.has_candidate:
                self._transition(now, MissionState.TARGET_VERIFY, "yolo_candidate_seen")
            else:
                if self.state == MissionState.TARGET_VERIFY:
                    self._transition(now, MissionState.AREA_SEARCH, "candidate_expired")
                if sector_scan_complete:
                    task = self.swarm.current_task
                    if task is not None:
                        self.swarm.mark_task_completed(task.task_id)
                    if self.swarm.current_task is not None:
                        self._transition(now, MissionState.TRANSIT_TO_AREA, "next_sector")
                    else:
                        self._transition(now, MissionState.RTB_LAND, "all_sectors_cleared")

        elif self.state == MissionState.TERMINAL_TRACK_PN:
            lt = lighttrack_status
            if lt is not None and lt.impact_imminent:
                if self.active_target_id:
                    self.swarm.mark_task_completed(self.active_target_id)
                if self.swarm.current_task is not None:
                    self.swarm.mark_task_completed(self.swarm.current_task.task_id)
                self._transition(now, MissionState.IMPACT_DONE, "terminal_impact_commit")
                return confirmed, lt_init_roi

            if (
                lt is not None
                and lt.locked
                and lt.estimated_range_m is not None
                and lt.estimated_range_m <= mcfg.terminal_commit_range_m
                and self.terminal_substate == TerminalSubState.LT_COORDINATE
            ):
                if self.active_target_id:
                    self.swarm.mark_task_completed(self.active_target_id)
                if self.swarm.current_task is not None:
                    self.swarm.mark_task_completed(self.swarm.current_task.task_id)
                self._transition(now, MissionState.IMPACT_DONE, "terminal_commit_range")
                return confirmed, lt_init_roi

            if lt is None or not lt.active:
                if self._lt_lost_since is None:
                    self._lt_lost_since = now
            elif lt.locked:
                self._lt_lost_since = None
                if self.terminal_substate == TerminalSubState.LT_INIT:
                    self.terminal_substate = TerminalSubState.LT_FLIGHT
                    self._lt_valid_streak = 1
                elif self.terminal_substate == TerminalSubState.LT_FLIGHT:
                    self._lt_valid_streak += 1
                    if self._lt_valid_streak >= mcfg.lighttrack_confirm_frames:
                        self.terminal_substate = TerminalSubState.LT_COORDINATE
                elif self.terminal_substate == TerminalSubState.LT_RECOVERY:
                    self.terminal_substate = TerminalSubState.LT_COORDINATE
            else:
                # Target lost or in spiral recovery.
                if self.terminal_substate == TerminalSubState.LT_COORDINATE:
                    self.terminal_substate = TerminalSubState.LT_RECOVERY
                if self._lt_lost_since is None:
                    self._lt_lost_since = now

            # Unsafe low altitude while NOT locked -> immediate pull-up / re-attack.
            if (
                ekf.alt_agl_m < mcfg.min_safe_agl_m
                and (lt is None or not lt.locked)
            ):
                self._trigger_reattack_or_rtb(now, "unsafe_floor_without_lock")
                return confirmed, lt_init_roi

            if (
                self._lt_lost_since is not None
                and (now - self._lt_lost_since) >= mcfg.target_lost_timeout_s
            ):
                self._trigger_reattack_or_rtb(now, "target_lost_timeout")

        elif self.state == MissionState.REATTACK_CLIMB:
            if ekf.position.z >= mcfg.reattack_climb_alt_m - 1.5:
                self.target_acq.reset()
                self._transition(now, MissionState.AREA_SEARCH, "reattack_altitude_reached")

        return confirmed, lt_init_roi

    def _trigger_reattack_or_rtb(self, now: float, reason: str) -> None:
        self.target_acq.reset()
        if self.reattack_count < self.cfg.mission.max_reattacks:
            self.reattack_count += 1
            self._transition(now, MissionState.REATTACK_CLIMB, f"{reason}_reattack_{self.reattack_count}")
        else:
            self._transition(now, MissionState.RTB_LAND, f"{reason}_max_reattacks")


class UnifiedAutonomyRuntime:
    """Composes all orthogonal state machines + Single-Writer FlightCommandArbiter."""

    def __init__(
        self,
        drone_id: str,
        drone_index: int = 0,
        cfg: Optional[UnifiedConfig] = None,
        home_pos: Optional[Vec3] = None,
    ) -> None:
        self.cfg = cfg or UnifiedConfig()
        self.drone_id = drone_id
        self.nav = NavigationSupervisorFSM(self.cfg.navigation)
        self.oa_policy = ObstacleAvoidancePolicySupervisor(self.cfg.obstacle_avoidance)
        self.target_acq = TargetAcquisitionPipeline(self.cfg.target_acquisition)
        self.swarm = SwarmMissionBridge(
            drone_id=drone_id,
            drone_index=drone_index,
            cfg=self.cfg.swarm,
            claim_cluster_radius_m=self.cfg.target_acquisition.claim_cluster_radius_m,
        )
        self.arbiter = FlightCommandArbiter(self.cfg.arbiter)
        self.mission = MissionHFSM(
            drone_id=drone_id,
            cfg=self.cfg,
            swarm=self.swarm,
            target_acq=self.target_acq,
            home_pos=home_pos,
        )

    def load_mission(self, tasks: Sequence[MissionTask]) -> None:
        self.mission.load_mission(tasks)

    def step(
        self,
        now: float,
        ekf: EkfTelemetry,
        gnss: Optional[GnssMeasurement],
        optflow: Optional[OpticalFlowMeasurement],
        wildnav_fix: Optional[WildNavFix] = None,
        yolo_detections: Sequence[YoloDetection] = (),
        lighttrack_status: Optional[LightTrackStatus] = None,
        traj_setpoint: Optional[TrajectorySetpoint] = None,
        pn_setpoint: Optional[AttitudeThrustSetpoint] = None,
        sector_scan_complete: bool = False,
        abort_requested: bool = False,
    ) -> RuntimeStepResult:
        # 1. Orthogonal Navigation Supervisor (GNSS <-> Anti-Spoof <-> OptFlow + WildNav).
        nav_out = self.nav.step(
            now=now,
            ekf=ekf,
            gnss=gnss,
            optflow=optflow,
            wildnav_fix=wildnav_fix,
        )

        # 2. Top-level Mission HFSM.
        confirmed_target, lt_init_roi = self.mission.step(
            now=now,
            ekf=ekf,
            nav_state=nav_out.nav_state,
            yolo_detections=yolo_detections,
            lighttrack_status=lighttrack_status,
            sector_scan_complete=sector_scan_complete,
            abort_requested=abort_requested,
        )

        # 3. Orthogonal Obstacle Avoidance Policy Supervisor.
        est_range = (
            lighttrack_status.estimated_range_m
            if lighttrack_status is not None
            else (
                self.mission.active_target.estimated_range_m
                if self.mission.active_target is not None
                else None
            )
        )
        oa_dir = self.oa_policy.evaluate(
            mission_state=self.mission.state,
            terminal_substate=self.mission.terminal_substate,
            estimated_target_range_m=est_range,
        )

        # 4. NPU core allocation directive (RK3588 / RK3576).
        npu_dir = self.mission.compute_npu_directive(nav_out.nav_state)

        # 5. Single-Writer FlightCommandArbiter with bumpless handoff & watchdog.
        desired_slot = self.mission.desired_control_slot()
        self.arbiter.select_slot(desired_slot, now, ekf=ekf)
        if traj_setpoint is not None:
            self.arbiter.submit_trajectory(traj_setpoint)
        if pn_setpoint is not None:
            self.arbiter.submit_pn_attitude(pn_setpoint)
        arb_out = self.arbiter.dispatch(now, ekf)

        return RuntimeStepResult(
            timestamp=now,
            mission_state=self.mission.state,
            terminal_substate=self.mission.terminal_substate,
            nav=nav_out,
            oa_directive=oa_dir,
            npu_directive=npu_dir,
            arbiter_output=arb_out,
            comms_state=self.swarm.comms_state,
            active_task=self.swarm.current_task,
            active_goal=self.mission.active_goal(),
            confirmed_target=confirmed_target,
            lighttrack_init_roi=lt_init_roi,
        )

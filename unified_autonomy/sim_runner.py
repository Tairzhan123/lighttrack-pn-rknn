"""Deterministic macOS offline simulator for the unified Swarm + No-GNSS + OA + YOLO + LightTrack/PN mission."""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Tuple

from unified_autonomy.config import default_config_path, load_unified_config
from unified_autonomy.mission_hfsm import RuntimeStepResult, UnifiedAutonomyRuntime
from unified_autonomy.swarm_bridge import TargetClaim
from unified_autonomy.types import (
    AttitudeThrustSetpoint,
    BoundingBox,
    ControlSlot,
    EkfTelemetry,
    GnssMeasurement,
    LightTrackStatus,
    MissionState,
    MissionTask,
    NavState,
    OAPolicy,
    OpticalFlowMeasurement,
    TaskType,
    TerminalSubState,
    TrajectorySetpoint,
    Vec3,
    WildNavFix,
    YoloDetection,
)


@dataclass
class SimDroneAgent:
    drone_id: str
    drone_index: int
    runtime: UnifiedAutonomyRuntime
    true_pos: Vec3
    true_vel: Vec3 = field(default_factory=lambda: Vec3(0.0, 0.0, 0.0))
    ekf_pos: Vec3 = field(default_factory=lambda: Vec3(0.0, 0.0, 0.0))
    ekf_drift: Vec3 = field(default_factory=lambda: Vec3(0.0, 0.0, 0.0))
    ekf_std_xy: float = 2.0
    yaw_rad: float = 0.0
    battery_pct: float = 95.0
    lt_active: bool = False
    lt_target_pos: Optional[Vec3] = None
    lt_loss_injected: bool = False
    lt_loss_until: float = -1.0
    last_wildnav_ts: float = -10.0
    search_ticks_in_sector: int = 0
    history: List[RuntimeStepResult] = field(default_factory=list)


@dataclass(frozen=True)
class SimScenarioSummary:
    platform: str
    duration_s: float
    drone_final_states: Dict[str, MissionState]
    drone_nav_states_visited: Dict[str, List[NavState]]
    drone_mission_transitions: Dict[str, List[Tuple[float, str, str, str]]]
    drone_nav_transitions: Dict[str, List[Tuple[float, str, str, str]]]
    inhibit_front_observed: Dict[str, bool]
    pn_attitude_dispatched: Dict[str, bool]
    wildnav_paused_in_terminal: Dict[str, bool]
    impact_count: int
    reattack_triggered: Dict[str, int]
    max_ekf_err_denied_m: Dict[str, float]


def run_unified_mission_sim(
    platform: str = "rk3588",
    inject_reattack_on_drone0: bool = True,
    inject_comms_jam_window: Optional[Tuple[float, float]] = None,
    dt: float = 0.1,
    max_time_s: float = 120.0,
) -> SimScenarioSummary:
    """Runs a deterministic 3-drone mission covering the full user scenario on macOS."""
    cfg = load_unified_config(default_config_path(platform))

    # Mission area: 4 sectors (some inside GNSS-denied zone x >= 80 m) + 2 real ground targets.
    tasks = [
        MissionTask("sec_1", TaskType.AREA_SECTOR, Vec3(110.0, -25.0, 18.0), priority=1.0),
        MissionTask("sec_2", TaskType.AREA_SECTOR, Vec3(125.0, 25.0, 18.0), priority=1.0),
        MissionTask("sec_3", TaskType.AREA_SECTOR, Vec3(160.0, 0.0, 18.0), priority=1.0),
    ]
    ground_targets = [
        ("real_tgt_1", Vec3(114.0, -22.0, 0.0)),
        ("real_tgt_2", Vec3(128.0, 27.0, 0.0)),
    ]
    # Static obstacle along drone0's transit path to exercise OA.
    obstacle_pos = Vec3(60.0, -14.0, 25.0)
    obstacle_radius = 6.0

    starts = [
        Vec3(0.0, -10.0, 0.0),
        Vec3(0.0, 0.0, 0.0),
        Vec3(0.0, 10.0, 0.0),
    ]

    agents: List[SimDroneAgent] = []
    for idx, start in enumerate(starts):
        did = f"drone{idx}"
        rt = UnifiedAutonomyRuntime(
            drone_id=did, drone_index=idx, cfg=cfg, home_pos=start
        )
        rt.load_mission(tasks)
        agents.append(
            SimDroneAgent(
                drone_id=did,
                drone_index=idx,
                runtime=rt,
                true_pos=start,
                ekf_pos=start,
            )
        )

    nav_visited: Dict[str, List[NavState]] = {a.drone_id: [] for a in agents}
    inhibit_seen: Dict[str, bool] = {a.drone_id: False for a in agents}
    pn_dispatched: Dict[str, bool] = {a.drone_id: False for a in agents}
    wildnav_paused: Dict[str, bool] = {a.drone_id: False for a in agents}
    max_ekf_err_denied: Dict[str, float] = {a.drone_id: 0.0 for a in agents}

    t = 0.0
    steps = int(max_time_s / dt)
    for _ in range(steps):
        t = round(t + dt, 4)
        comms_jammed = (
            inject_comms_jam_window is not None
            and inject_comms_jam_window[0] <= t <= inject_comms_jam_window[1]
        )

        # Exchange swarm state (unless RF mesh is jammed).
        if not comms_jammed:
            for sender in agents:
                for receiver in agents:
                    if sender.drone_id == receiver.drone_id:
                        continue
                    receiver.runtime.swarm.update_peer(
                        peer_id=sender.drone_id,
                        position=sender.ekf_pos,
                        battery_pct=sender.battery_pct,
                        now=t,
                        alive=True,
                        completed_tasks=list(sender.runtime.swarm.completed_task_ids),
                    )
                    for claim in sender.runtime.swarm.target_claims.values():
                        receiver.runtime.swarm.register_peer_target_claim(claim)

        all_done = True
        for agent in agents:
            mstate = agent.runtime.mission.state
            if mstate not in (MissionState.IMPACT_DONE, MissionState.RTB_LAND, MissionState.EMERGENCY_LAND):
                all_done = False

            # GNSS environment: spoofing at x in [70, 85), full jamming at x >= 85.
            in_spoof_zone = 70.0 <= agent.true_pos.x < 85.0
            in_jam_zone = agent.true_pos.x >= 85.0

            if in_jam_zone:
                gnss = GnssMeasurement(
                    timestamp=t,
                    valid=False,
                    satellites=2,
                    hdop=9.9,
                    position=agent.true_pos,
                    velocity=agent.true_vel,
                )
            elif in_spoof_zone:
                # Subtle spoofer: 14 sats, good HDOP, but velocity biased by +7 m/s!
                gnss = GnssMeasurement(
                    timestamp=t,
                    valid=True,
                    satellites=14,
                    hdop=0.8,
                    position=Vec3(
                        agent.true_pos.x + 25.0,
                        agent.true_pos.y + 15.0,
                        agent.true_pos.z,
                    ),
                    velocity=Vec3(
                        agent.true_vel.x + 7.0,
                        agent.true_vel.y - 4.0,
                        agent.true_vel.z,
                    ),
                )
            else:
                gnss = GnssMeasurement(
                    timestamp=t,
                    valid=True,
                    satellites=13,
                    hdop=0.9,
                    position=agent.true_pos,
                    velocity=agent.true_vel,
                )

            optflow = OpticalFlowMeasurement(
                timestamp=t,
                quality=0.88 if agent.true_pos.z >= 1.5 else 0.95,
                velocity=agent.true_vel,
                range_agl_m=max(0.1, agent.true_pos.z),
                range_valid=True,
            )

            # WildNav asynchronous visual fix according to NPU directive rate.
            npu_now = agent.runtime.mission.compute_npu_directive(agent.runtime.nav.state)
            wildnav_fix: Optional[WildNavFix] = None
            if (
                npu_now.wildnav_enabled
                and npu_now.wildnav_rate_hz > 0.0
                and agent.true_pos.z >= 8.0
                and (t - agent.last_wildnav_ts) >= (1.0 / npu_now.wildnav_rate_hz)
            ):
                agent.last_wildnav_ts = t
                # Small realistic visual error (~3.5 m) well within Mahalanobis gate.
                phase = 0.7 * agent.drone_index + 0.1 * t
                wildnav_fix = WildNavFix(
                    timestamp=t,
                    position=Vec3(
                        agent.true_pos.x + 3.0 * math.cos(phase),
                        agent.true_pos.y + 3.0 * math.sin(phase),
                        agent.true_pos.z,
                    ),
                    inliers=62,
                    scale_ratio=1.02,
                    reprojection_err_px=1.2,
                    valid=True,
                )

            # Build EKF telemetry.
            ekf = EkfTelemetry(
                timestamp=t,
                position=agent.ekf_pos,
                velocity=agent.true_vel,
                roll_rad=0.0,
                pitch_rad=-0.1,
                yaw_rad=agent.yaw_rad,
                pos_std_xy_m=agent.ekf_std_xy,
                alt_agl_m=max(0.0, agent.true_pos.z),
                hover_thrust=0.48,
                battery_pct=agent.battery_pct,
                armed=True,
                ekf_healthy=True,
                sensors_ready=True,
                rknn_ready=True,
            )

            # Simulate YOLO-RKNN detections in AREA_SEARCH / TARGET_VERIFY.
            yolo_dets: List[YoloDetection] = []
            if mstate in (MissionState.AREA_SEARCH, MissionState.TARGET_VERIFY):
                agent.search_ticks_in_sector += 1
                for _, tgt_pos in ground_targets:
                    dist_xy = agent.true_pos.distance_xy(tgt_pos)
                    if dist_xy <= 32.0:
                        dist_3d = agent.true_pos.distance_3d(tgt_pos)
                        yolo_dets.append(
                            YoloDetection(
                                timestamp=t,
                                class_name="vehicle",
                                confidence=0.84,
                                bbox=BoundingBox(590.0, 320.0, 90.0, 70.0),
                                estimated_world_pos=tgt_pos,
                                estimated_range_m=dist_3d,
                            )
                        )
            else:
                agent.search_ticks_in_sector = 0

            # Simulate LightTrack status in TERMINAL_TRACK_PN.
            lt_status: Optional[LightTrackStatus] = None
            pn_sp: Optional[AttitudeThrustSetpoint] = None
            if mstate == MissionState.TERMINAL_TRACK_PN and agent.lt_target_pos is not None:
                dist_3d = agent.true_pos.distance_3d(agent.lt_target_pos)

                # Optionally inject transient target loss on drone0 once to test REATTACK_CLIMB!
                if (
                    inject_reattack_on_drone0
                    and agent.drone_id == "drone0"
                    and not agent.lt_loss_injected
                    and agent.runtime.mission.terminal_substate == TerminalSubState.LT_COORDINATE
                    and dist_3d < 22.0
                ):
                    agent.lt_loss_injected = True
                    agent.lt_loss_until = t + 3.0

                locked = t >= agent.lt_loss_until
                lt_status = LightTrackStatus(
                    timestamp=t,
                    active=True,
                    locked=locked,
                    confidence=0.91 if locked else 0.12,
                    bbox=BoundingBox(600.0, 330.0, 110.0, 85.0) if locked else None,
                    estimated_range_m=dist_3d,
                    recovery_active=not locked,
                    impact_imminent=locked and dist_3d <= 4.5,
                )
                pn_sp = AttitudeThrustSetpoint(
                    timestamp=t,
                    roll_rad=0.04,
                    pitch_rad=-0.28,
                    yaw_rate_rad_s=0.0,
                    thrust=0.52,
                )

            # Simulate Minimum Snap + APF trajectory setpoint.
            goal = agent.runtime.mission.active_goal()
            traj_sp: Optional[TrajectorySetpoint] = None
            if goal is not None:
                dx = goal.x - agent.ekf_pos.x
                dy = goal.y - agent.ekf_pos.y
                dz = goal.z - agent.ekf_pos.z
                d_xy = math.hypot(dx, dy)
                speed_xy = 9.0 if mstate == MissionState.TRANSIT_TO_AREA else 5.0
                vx = (dx / d_xy) * min(speed_xy, d_xy / dt) if d_xy > 0.2 else 0.0
                vy = (dy / d_xy) * min(speed_xy, d_xy / dt) if d_xy > 0.2 else 0.0
                vz = max(-4.0, min(4.0, dz * 1.5))

                # Simple APF lateral deflection around static obstacle when OA_POLICY == FULL.
                safety_scale = 1.0
                obs_dist = agent.true_pos.distance_xy(obstacle_pos)
                if obs_dist < obstacle_radius + 4.0 and abs(agent.true_pos.z - obstacle_pos.z) < 4.0:
                    safety_scale = 0.65
                    vy -= 3.5

                traj_sp = TrajectorySetpoint(
                    timestamp=t,
                    mode="VEL" if safety_scale < 0.8 else "PVA",
                    position=goal,
                    velocity=Vec3(vx, vy, vz),
                    yaw_rad=math.atan2(vy, vx) if math.hypot(vx, vy) > 0.5 else agent.yaw_rad,
                    safety_scale=safety_scale,
                )

            sector_done = mstate == MissionState.AREA_SEARCH and agent.search_ticks_in_sector >= 40

            res = agent.runtime.step(
                now=t,
                ekf=ekf,
                gnss=gnss,
                optflow=optflow,
                wildnav_fix=wildnav_fix,
                yolo_detections=yolo_dets,
                lighttrack_status=lt_status,
                traj_setpoint=traj_sp,
                pn_setpoint=pn_sp,
                sector_scan_complete=sector_done,
            )
            agent.history.append(res)

            if res.lighttrack_init_roi is not None:
                agent.lt_active = True
                agent.lt_target_pos = res.lighttrack_init_roi.world_pos

            if res.nav.nav_state not in nav_visited[agent.drone_id]:
                nav_visited[agent.drone_id].append(res.nav.nav_state)
            if res.oa_directive.policy == OAPolicy.INHIBIT_FRONT:
                inhibit_seen[agent.drone_id] = True
            if res.arbiter_output.active_slot == ControlSlot.PN_TERMINAL:
                pn_dispatched[agent.drone_id] = True
            if (
                res.mission_state == MissionState.TERMINAL_TRACK_PN
                and not res.npu_directive.wildnav_enabled
            ):
                wildnav_paused[agent.drone_id] = True

            # Integrate simplified drone kinematics driven strictly by Arbiter output.
            if res.mission_state == MissionState.IMPACT_DONE:
                agent.true_vel = Vec3(0.0, 0.0, 0.0)
            elif res.arbiter_output.active_slot == ControlSlot.PN_TERMINAL and agent.lt_target_pos is not None:
                # Guided PN dive toward target.
                dx = agent.lt_target_pos.x - agent.true_pos.x
                dy = agent.lt_target_pos.y - agent.true_pos.y
                dz = agent.lt_target_pos.z - agent.true_pos.z
                dist = max(1e-3, math.sqrt(dx * dx + dy * dy + dz * dz))
                dive_speed = 11.0
                agent.true_vel = Vec3(
                    dive_speed * dx / dist,
                    dive_speed * dy / dist,
                    dive_speed * dz / dist,
                )
            elif res.arbiter_output.active_slot == ControlSlot.TRAJECTORY:
                p = res.arbiter_output.payload
                agent.true_vel = Vec3(p["vx"], p["vy"], p["vz"])
            else:
                agent.true_vel = Vec3(0.0, 0.0, 0.0)

            agent.true_pos = Vec3(
                agent.true_pos.x + agent.true_vel.x * dt,
                agent.true_pos.y + agent.true_vel.y * dt,
                max(0.0, agent.true_pos.z + agent.true_vel.z * dt),
            )
            agent.battery_pct = max(0.0, agent.battery_pct - 0.04 * dt)

            # Simulate EKF3 drift & WildNav correction.
            if res.nav.nav_state == NavState.NAV_GNSS_PRIMARY:
                agent.ekf_drift = Vec3(
                    agent.ekf_drift.x * 0.8, agent.ekf_drift.y * 0.8, 0.0
                )
                agent.ekf_std_xy = 1.5
            else:
                # Optical flow + IMU drifts ~1.5% of horizontal motion.
                dist_step = agent.true_vel.norm_xy() * dt
                agent.ekf_drift = Vec3(
                    agent.ekf_drift.x + 0.015 * dist_step,
                    agent.ekf_drift.y - 0.012 * dist_step,
                    0.0,
                )
                agent.ekf_std_xy = min(20.0, agent.ekf_std_xy + 0.06 * dt)
                if res.nav.vision_estimate is not None:
                    # EKF measurement update pulls drift toward WildNav fix smoothly.
                    ve = res.nav.vision_estimate
                    gain = 0.45
                    err_x = ve.position.x - (agent.true_pos.x + agent.ekf_drift.x)
                    err_y = ve.position.y - (agent.true_pos.y + agent.ekf_drift.y)
                    agent.ekf_drift = Vec3(
                        agent.ekf_drift.x + gain * err_x,
                        agent.ekf_drift.y + gain * err_y,
                        0.0,
                    )
                    agent.ekf_std_xy = max(3.5, agent.ekf_std_xy * 0.7)

            agent.ekf_pos = Vec3(
                agent.true_pos.x + agent.ekf_drift.x,
                agent.true_pos.y + agent.ekf_drift.y,
                agent.true_pos.z,
            )
            if in_jam_zone or in_spoof_zone:
                err = agent.ekf_pos.distance_xy(agent.true_pos)
                if err > max_ekf_err_denied[agent.drone_id]:
                    max_ekf_err_denied[agent.drone_id] = err

        if all_done:
            break

    return SimScenarioSummary(
        platform=platform,
        duration_s=t,
        drone_final_states={a.drone_id: a.runtime.mission.state for a in agents},
        drone_nav_states_visited=nav_visited,
        drone_mission_transitions={
            a.drone_id: [(ts, s0.value, s1.value, r) for ts, s0, s1, r in a.runtime.mission.transition_log]
            for a in agents
        },
        drone_nav_transitions={
            a.drone_id: [(ts, s0.value, s1.value, r) for ts, s0, s1, r in a.runtime.nav.transition_log]
            for a in agents
        },
        inhibit_front_observed=inhibit_seen,
        pn_attitude_dispatched=pn_dispatched,
        wildnav_paused_in_terminal=wildnav_paused,
        impact_count=sum(
            1 for a in agents if a.runtime.mission.state == MissionState.IMPACT_DONE
        ),
        reattack_triggered={a.drone_id: a.runtime.mission.reattack_count for a in agents},
        max_ekf_err_denied_m=max_ekf_err_denied,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run unified autonomy offline simulation on macOS.")
    parser.add_argument("--platform", choices=["rk3588", "rk3576"], default="rk3588")
    parser.add_argument("--no-reattack", action="store_true")
    args = parser.parse_args()

    summary = run_unified_mission_sim(
        platform=args.platform,
        inject_reattack_on_drone0=not args.no_reattack,
    )
    print(f"=== Unified Mission Simulation ({summary.platform.upper()}, t={summary.duration_s:.1f}s) ===")
    print(f"Impacts confirmed: {summary.impact_count}")
    for did, final_state in summary.drone_final_states.items():
        print(
            f"  {did}: final={final_state.value} | reattacks={summary.reattack_triggered[did]} | "
            f"max_denied_ekf_err={summary.max_ekf_err_denied_m[did]:.2f}m | "
            f"PN_active={summary.pn_attitude_dispatched[did]} | "
            f"OA_inhibit={summary.inhibit_front_observed[did]} | "
            f"wildnav_paused={summary.wildnav_paused_in_terminal[did]}"
        )
        nav_chain = " -> ".join(s.value for s in summary.drone_nav_states_visited[did])
        print(f"    nav states: {nav_chain}")
        for ts, s0, s1, reason in summary.drone_mission_transitions[did]:
            print(f"    [{ts:5.1f}s] {s0} -> {s1} ({reason})")


if __name__ == "__main__":
    main()

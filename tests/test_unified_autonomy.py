"""Comprehensive macOS pytest suite for unified_autonomy HFSM, Nav, OA, YOLO, CBBA, and Arbiter."""
from __future__ import annotations

import math
import pytest

from unified_autonomy import (
    AttitudeThrustSetpoint,
    BoundingBox,
    CommsState,
    ControlSlot,
    EkfSourceSet,
    EkfTelemetry,
    FlightCommandArbiter,
    GnssMeasurement,
    MavlinkCommandType,
    MissionState,
    MissionTask,
    NavState,
    NavigationSupervisorFSM,
    OAPolicy,
    ObstacleAvoidancePolicySupervisor,
    OpticalFlowMeasurement,
    SwarmMissionBridge,
    TargetAcquisitionPipeline,
    TargetClaim,
    TaskType,
    TerminalSubState,
    TrajectorySetpoint,
    Vec3,
    WildNavFix,
    YoloDetection,
    default_config_path,
    load_unified_config,
)
from unified_autonomy.sim_runner import run_unified_mission_sim


def _ekf(
    t: float,
    x: float = 0.0,
    y: float = 0.0,
    z: float = 20.0,
    vx: float = 5.0,
    vy: float = 0.0,
    std_xy: float = 3.0,
    battery: float = 90.0,
) -> EkfTelemetry:
    return EkfTelemetry(
        timestamp=t,
        position=Vec3(x, y, z),
        velocity=Vec3(vx, vy, 0.0),
        roll_rad=0.05,
        pitch_rad=-0.1,
        yaw_rad=0.0,
        pos_std_xy_m=std_xy,
        alt_agl_m=z,
        hover_thrust=0.49,
        battery_pct=battery,
    )


@pytest.mark.parametrize(
    "platform,expected_cores,expected_wildnav_cores",
    [
        ("rk3588", 3, ("NPU_CORE_1", "NPU_CORE_2")),
        ("rk3576", 2, ("NPU_CORE_1",)),
    ],
)
def test_board_configs_load_and_match_arducopter_yolo(
    platform: str, expected_cores: int, expected_wildnav_cores: tuple
) -> None:
    cfg = load_unified_config(default_config_path(platform))
    assert cfg.hardware.platform == platform
    assert cfg.hardware.autopilot == "arducopter"
    assert cfg.hardware.npu_cores == expected_cores
    assert cfg.hardware.wildnav_cores == expected_wildnav_cores
    assert "yolov7_tiny_cap.rknn" in cfg.hardware.detector_model
    assert cfg.hardware.pause_wildnav_in_terminal is True


def test_nav_supervisor_detects_spoofing_and_switches_ekf_source() -> None:
    nav = NavigationSupervisorFSM()
    # Initial clean GNSS.
    out0 = nav.step(
        now=1.0,
        ekf=_ekf(1.0, x=10.0),
        gnss=GnssMeasurement(1.0, True, 14, 0.8, Vec3(10.0, 0.0, 20.0), Vec3(5.0, 0.0, 0.0)),
        optflow=OpticalFlowMeasurement(1.0, 0.9, Vec3(5.0, 0.0, 0.0), 20.0),
    )
    assert out0.nav_state == NavState.NAV_GNSS_PRIMARY
    assert out0.ekf_source_set == EkfSourceSet.SRC1_GPS

    # Subtle spoofing: 14 sats, good HDOP, but GPS velocity diverges by 7 m/s from OptFlow.
    out1 = nav.step(
        now=2.0,
        ekf=_ekf(2.0, x=15.0),
        gnss=GnssMeasurement(2.0, True, 14, 0.8, Vec3(15.0, 0.0, 20.0), Vec3(12.0, 0.0, 0.0)),
        optflow=OpticalFlowMeasurement(2.0, 0.9, Vec3(5.0, 0.0, 0.0), 20.0),
    )
    assert out1.spoofing_detected is True
    assert out1.nav_state == NavState.NAV_GNSS_SUSPECT

    # Fault persists > 1.5 s -> failover to SRC3 (DR) until WildNav locks, then SRC2.
    out2 = nav.step(
        now=3.6,
        ekf=_ekf(3.6, x=23.0),
        gnss=GnssMeasurement(3.6, True, 14, 0.8, Vec3(23.0, 0.0, 20.0), Vec3(12.0, 0.0, 0.0)),
        optflow=OpticalFlowMeasurement(3.6, 0.9, Vec3(5.0, 0.0, 0.0), 20.0),
    )
    assert out2.nav_state == NavState.NAV_DEAD_RECKONING
    assert out2.ekf_source_set == EkfSourceSet.SRC3_OPTFLOW_DR
    assert out2.ekf_source_changed is True

    # Two consecutive valid WildNav fixes promote to NAV_MAP_AIDED (EK3_SRC2).
    for ts, xpos in [(4.5, 27.0), (5.5, 32.0)]:
        out_wn = nav.step(
            now=ts,
            ekf=_ekf(ts, x=xpos, std_xy=4.0),
            gnss=GnssMeasurement(ts, False, 2, 9.9, Vec3(xpos, 0.0, 20.0), Vec3(0.0, 0.0, 0.0)),
            optflow=OpticalFlowMeasurement(ts, 0.85, Vec3(5.0, 0.0, 0.0), 20.0),
            wildnav_fix=WildNavFix(ts, Vec3(xpos + 2.0, 1.0, 20.0), inliers=65, scale_ratio=1.01),
        )
    assert out_wn.nav_state == NavState.NAV_MAP_AIDED
    assert out_wn.ekf_source_set == EkfSourceSet.SRC2_OPTFLOW_EXTNAV
    assert out_wn.vision_estimate is not None


def test_nav_supervisor_wildnav_mahalanobis_and_scale_gating() -> None:
    nav = NavigationSupervisorFSM()
    ekf = _ekf(10.0, x=100.0, y=50.0, std_xy=3.0)

    # Reject bad scale ratio.
    assert nav.evaluate_wildnav_fix(
        WildNavFix(10.0, Vec3(101.0, 50.0, 20.0), inliers=80, scale_ratio=1.35), ekf
    ) is None
    # Reject low inliers.
    assert nav.evaluate_wildnav_fix(
        WildNavFix(10.0, Vec3(101.0, 50.0, 20.0), inliers=12, scale_ratio=1.00), ekf
    ) is None
    # Reject huge outlier (+120 m fails chi2 gate).
    assert nav.evaluate_wildnav_fix(
        WildNavFix(10.0, Vec3(220.0, 50.0, 20.0), inliers=90, scale_ratio=1.00), ekf
    ) is None
    # Accept consistent fix.
    ve = nav.evaluate_wildnav_fix(
        WildNavFix(10.0, Vec3(105.0, 48.0, 20.0), inliers=75, scale_ratio=1.02), ekf
    )
    assert ve is not None
    assert 5.0 <= ve.sigma_xy_m <= 35.0


def test_nav_supervisor_asymmetric_recovery_and_optflow_loss() -> None:
    nav = NavigationSupervisorFSM()
    # Force jamming -> DEAD_RECKONING.
    nav.step(1.0, _ekf(1.0), GnssMeasurement(1.0, False, 1, 9.9, Vec3(0, 0, 20), Vec3(0, 0, 0)),
             OpticalFlowMeasurement(1.0, 0.8, Vec3(5, 0, 0), 20.0))
    nav.step(2.6, _ekf(2.6), GnssMeasurement(2.6, False, 1, 9.9, Vec3(0, 0, 20), Vec3(0, 0, 0)),
             OpticalFlowMeasurement(2.6, 0.8, Vec3(5, 0, 0), 20.0))
    assert nav.state == NavState.NAV_DEAD_RECKONING

    # Lose optical flow for > 5 s -> NAV_ATTITUDE_ONLY.
    nav.step(3.0, _ekf(3.0), None, OpticalFlowMeasurement(3.0, 0.1, Vec3(0, 0, 0), 20.0, range_valid=False))
    out_att = nav.step(8.2, _ekf(8.2), None, OpticalFlowMeasurement(8.2, 0.1, Vec3(0, 0, 0), 20.0, range_valid=False))
    assert out_att.nav_state == NavState.NAV_ATTITUDE_ONLY

    # Restore optflow -> DEAD_RECKONING.
    out_dr = nav.step(9.0, _ekf(9.0), None, OpticalFlowMeasurement(9.0, 0.85, Vec3(5, 0, 0), 20.0))
    assert out_dr.nav_state == NavState.NAV_DEAD_RECKONING

    # Clean GNSS must stay verified for >= 12 s before returning to NAV_GNSS_PRIMARY.
    out_early = nav.step(
        15.0,
        _ekf(15.0),
        GnssMeasurement(15.0, True, 12, 0.9, Vec3(0, 0, 20), Vec3(5.0, 0.0, 0.0)),
        OpticalFlowMeasurement(15.0, 0.85, Vec3(5.0, 0.0, 0.0), 20.0),
    )
    assert out_early.nav_state == NavState.NAV_DEAD_RECKONING
    out_recovered = nav.step(
        27.5,
        _ekf(27.5),
        GnssMeasurement(27.5, True, 12, 0.9, Vec3(0, 0, 20), Vec3(5.0, 0.0, 0.0)),
        OpticalFlowMeasurement(27.5, 0.85, Vec3(5.0, 0.0, 0.0), 20.0),
    )
    assert out_recovered.nav_state == NavState.NAV_GNSS_PRIMARY
    assert out_recovered.ekf_source_set == EkfSourceSet.SRC1_GPS


def test_oa_policy_inhibits_front_in_terminal_attack() -> None:
    oa = ObstacleAvoidancePolicySupervisor()

    d_transit = oa.evaluate(MissionState.TRANSIT_TO_AREA, TerminalSubState.INACTIVE, None)
    assert d_transit.policy == OAPolicy.FULL
    assert d_transit.front_dtof_enabled is True
    assert d_transit.allow_hold_stop is True

    d_outer = oa.evaluate(MissionState.TERMINAL_TRACK_PN, TerminalSubState.LT_FLIGHT, 40.0)
    assert d_outer.policy == OAPolicy.SOFT_CORRIDOR
    assert d_outer.front_dtof_enabled is False
    assert d_outer.side_dtof_enabled is True
    assert d_outer.allow_hold_stop is False

    d_inner = oa.evaluate(MissionState.TERMINAL_TRACK_PN, TerminalSubState.LT_COORDINATE, 18.0)
    assert d_inner.policy == OAPolicy.INHIBIT_FRONT
    assert d_inner.front_dtof_enabled is False
    assert d_inner.front_cam_ttc_enabled is False
    assert d_inner.allow_hold_stop is False


def test_yolo_target_acquisition_confirmation_and_claim_dedup() -> None:
    acq = TargetAcquisitionPipeline()
    bbox = BoundingBox(500.0, 300.0, 80.0, 60.0)

    # Low confidence & wrong class ignored.
    assert acq.update(1.0, [YoloDetection(1.0, "tree", 0.95, bbox)]) is None
    assert acq.update(1.1, [YoloDetection(1.1, "vehicle", 0.20, bbox)]) is None

    # Already claimed within 15 m ignored.
    claimed = [Vec3(100.0, 50.0, 0.0)]
    assert acq.update(
        1.2,
        [YoloDetection(1.2, "vehicle", 0.90, bbox, estimated_world_pos=Vec3(105.0, 52.0, 0.0))],
        claimed_target_positions=claimed,
    ) is None

    # 3 consistent hits confirm target.
    unclaimed_pos = Vec3(200.0, 50.0, 0.0)
    assert acq.update(2.0, [YoloDetection(2.0, "vehicle", 0.80, bbox, estimated_world_pos=unclaimed_pos)], claimed) is None
    assert acq.update(2.1, [YoloDetection(2.1, "vehicle", 0.85, bbox, estimated_world_pos=unclaimed_pos)], claimed) is None
    confirmed = acq.update(2.2, [YoloDetection(2.2, "vehicle", 0.90, bbox, estimated_world_pos=unclaimed_pos)], claimed)
    assert confirmed is not None
    assert confirmed.class_name == "vehicle"
    assert confirmed.hits == 3


def test_swarm_bridge_single_peer_death_vs_comms_isolated() -> None:
    tasks = [
        MissionTask("s1", TaskType.AREA_SECTOR, Vec3(100.0, -20.0, 20.0)),
        MissionTask("s2", TaskType.AREA_SECTOR, Vec3(100.0, 0.0, 20.0)),
        MissionTask("s3", TaskType.AREA_SECTOR, Vec3(100.0, 20.0, 20.0)),
    ]
    bridge = SwarmMissionBridge("drone0", drone_index=0)
    bridge.load_mission_tasks(tasks)
    bridge.update_peer("drone1", Vec3(0.0, 0.0, 0.0), 95.0, now=1.0)
    bridge.update_peer("drone2", Vec3(0.0, 20.0, 0.0), 95.0, now=1.0)

    bundle_initial = [t.task_id for t in bridge.step_allocation(1.0, Vec3(0.0, -20.0, 0.0), 95.0)]
    assert bundle_initial == ["s1"]
    assert bridge.comms_state == CommsState.MESH_OK

    # Full RF jam: ALL peers silent > 5 s -> COMMS_ISOLATED freezes bundle (does NOT steal s2/s3!).
    bundle_isolated = [t.task_id for t in bridge.step_allocation(8.0, Vec3(30.0, -20.0, 20.0), 92.0)]
    assert bridge.comms_state == CommsState.COMMS_ISOLATED
    assert bundle_isolated == ["s1"]

    # Mesh returns for drone1, while drone2 dies -> drone2's task s3 gets re-allocated.
    bridge.update_peer("drone1", Vec3(30.0, 0.0, 20.0), 92.0, now=10.0)
    bridge.report_peer_emergency("drone2")
    bundle_after_death = [t.task_id for t in bridge.step_allocation(10.1, Vec3(30.0, -20.0, 20.0), 91.0)]
    assert bridge.comms_state == CommsState.MESH_OK
    assert len(bundle_after_death) >= 1
    total_allocated = set(bundle_after_death) | set(bridge.peers["drone1"].assigned_tasks)
    assert total_allocated == {"s1", "s2", "s3"}

    # Target claim deduplication across drones.
    bridge.register_peer_target_claim(TargetClaim("t_peer", "drone1", Vec3(120.0, 5.0, 0.0), 10.2))
    assert bridge.try_claim_target("t_self_dup", Vec3(124.0, 8.0, 0.0), 10.3) is False
    assert bridge.try_claim_target("t_self_new", Vec3(180.0, -30.0, 0.0), 10.3) is True


def test_arbiter_single_writer_bumpless_handoff_and_watchdog() -> None:
    arb = FlightCommandArbiter()
    ekf = _ekf(1.0)

    arb.select_slot(ControlSlot.TRAJECTORY, now=1.0, ekf=ekf)
    arb.submit_trajectory(TrajectorySetpoint(1.0, "PVA", Vec3(10, 0, 20), Vec3(3, 0, 0)))
    arb.submit_pn_attitude(AttitudeThrustSetpoint(1.0, 0.1, -0.2, 0.0, 0.55))
    out_traj = arb.dispatch(1.05, ekf)
    assert out_traj.active_slot == ControlSlot.TRAJECTORY
    assert out_traj.command_type == MavlinkCommandType.POSITION_TARGET_LOCAL_NED
    assert out_traj.watchdog_tripped is False
    assert out_traj.bumpless_sync is not None

    # Switch to PN_TERMINAL -> bumpless sync emitted & only ATTITUDE_TARGET dispatched.
    arb.select_slot(ControlSlot.PN_TERMINAL, now=1.1, ekf=ekf)
    arb.submit_pn_attitude(AttitudeThrustSetpoint(1.1, 1.5, -1.5, 0.0, 0.99))  # out-of-bounds clamped
    out_pn = arb.dispatch(1.15, ekf)
    assert out_pn.active_slot == ControlSlot.PN_TERMINAL
    assert out_pn.command_type == MavlinkCommandType.ATTITUDE_TARGET
    assert out_pn.bumpless_sync is not None
    assert abs(out_pn.bumpless_sync["hover_thrust"] - 0.49) < 1e-6
    assert out_pn.payload["roll_rad"] == pytest.approx(arb.cfg.max_roll_rad)
    assert out_pn.payload["pitch_rad"] == pytest.approx(-arb.cfg.max_pitch_rad)
    assert out_pn.payload["thrust"] == pytest.approx(arb.cfg.max_thrust)

    # NaN setpoint ignored; after > 200 ms watchdog trips to SAFE_HOLD.
    arb.submit_pn_attitude(AttitudeThrustSetpoint(1.30, math.nan, 0.0, 0.0, 0.5))
    out_wd = arb.dispatch(1.40, ekf)
    assert out_wd.watchdog_tripped is True
    assert out_wd.active_slot == ControlSlot.SAFE_HOLD
    assert out_wd.command_type == MavlinkCommandType.SAFE_HOLD_NED


@pytest.mark.parametrize("platform", ["rk3588", "rk3576"])
def test_end_to_end_mac_simulation_both_boards(platform: str) -> None:
    summary = run_unified_mission_sim(
        platform=platform,
        inject_reattack_on_drone0=True,
        inject_comms_jam_window=(10.0, 17.0),
    )
    assert summary.impact_count == 2
    assert summary.drone_final_states["drone0"] == MissionState.IMPACT_DONE
    assert summary.drone_final_states["drone1"] == MissionState.IMPACT_DONE
    assert summary.drone_final_states["drone2"] == MissionState.RTB_LAND
    assert summary.reattack_triggered["drone0"] == 1
    assert summary.inhibit_front_observed["drone0"] is True
    assert summary.inhibit_front_observed["drone1"] is True
    assert summary.pn_attitude_dispatched["drone0"] is True
    assert summary.wildnav_paused_in_terminal["drone0"] is True
    for did in ("drone0", "drone1", "drone2"):
        assert NavState.NAV_MAP_AIDED in summary.drone_nav_states_visited[did]
        assert summary.max_ekf_err_denied_m[did] < 8.0

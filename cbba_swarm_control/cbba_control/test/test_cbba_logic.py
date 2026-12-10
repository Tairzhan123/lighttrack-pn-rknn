import importlib
import math
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest


class _FakeClock:
    def __init__(self, now_ns=0):
        self._now_ns = now_ns

    def set_sec(self, sec):
        self._now_ns = int(sec * 1e9)

    def now(self):
        obj = types.SimpleNamespace()
        obj.nanoseconds = self._now_ns
        return obj


class _FakeLogger:
    def info(self, msg):
        pass

    def warn(self, msg):
        pass

    def error(self, msg):
        pass


class _FakeCbbaPacket:
    def __init__(self):
        self.bidder_id = ""
        self.task_ids = []
        self.prices = []
        self.winners = []
        self.timestamps = []
        self.state = 0
        self.proposed_tasks = 0
        self.boot_time_ns = 0
        self.seq_num = 0


def _load_module(bus=None, clock=None):
    """Import decentralized_node with lightweight ROS2/AS2 stubs."""
    shared_clock = clock or _FakeClock(0)
    published_bus = bus if bus is not None else []

    class _FakeParameter:
        class Type:
            BOOL = "BOOL"

        def __init__(self, name, type_, value):
            self.name = name
            self.type_ = type_
            self.value = value

    class _FakeNode:
        def __init__(self, name, parameter_overrides=None):
            self._name = name
            self._parameter_overrides = parameter_overrides or []
            self._logger = _FakeLogger()
            self._clock = shared_clock

        def get_logger(self):
            return self._logger

        def get_clock(self):
            return self._clock

        def create_publisher(self, msg_type, topic, qos):
            pub = MagicMock()
            pub.publish = lambda m: published_bus.append(m)
            return pub

        def create_subscription(self, msg_type, topic, cb, qos):
            return MagicMock()

        def create_timer(self, period, cb):
            return MagicMock()

    class _FakeDroneInterface:
        def __init__(self, drone_id, use_sim_time=False, verbose=False):
            self.drone_id = drone_id
            self.use_sim_time = use_sim_time
            self.position = [0.0, 0.0, 0.0]
            self.speed = [0.0, 0.0, 0.0]
            self.land = MagicMock()
            self.arm = MagicMock()
            self.offboard = MagicMock()
            self.takeoff = MagicMock()
            self.shutdown = MagicMock()

    rclpy_mod = types.ModuleType("rclpy")
    rclpy_node_mod = types.ModuleType("rclpy.node")
    rclpy_node_mod.Node = _FakeNode
    rclpy_param_mod = types.ModuleType("rclpy.parameter")
    rclpy_param_mod.Parameter = _FakeParameter
    rclpy_util_mod = types.ModuleType("rclpy.utilities")
    rclpy_util_mod.remove_ros_args = lambda argv: [a for a in argv if not a.startswith("--ros-args")]
    rclpy_qos_mod = types.ModuleType("rclpy.qos")
    rclpy_qos_mod.QoSProfile = MagicMock()
    rclpy_qos_mod.ReliabilityPolicy = types.SimpleNamespace(BEST_EFFORT=1)
    rclpy_qos_mod.HistoryPolicy = types.SimpleNamespace(KEEP_LAST=1)

    as2_mod = types.ModuleType("as2_python_api")
    as2_di_mod = types.ModuleType("as2_python_api.drone_interface")
    as2_di_mod.DroneInterface = _FakeDroneInterface
    as2_modules_mod = types.ModuleType("as2_python_api.modules")
    as2_mrh_mod = types.ModuleType("as2_python_api.modules.motion_reference_handler_module")
    as2_mrh_mod.MotionReferenceHandlerModule = lambda d: MagicMock()

    cbba_msgs_mod = types.ModuleType("cbba_msgs")
    cbba_msgs_msg_mod = types.ModuleType("cbba_msgs.msg")
    cbba_msgs_msg_mod.CbbaPacket = _FakeCbbaPacket

    stubs = {
        "rclpy": rclpy_mod,
        "rclpy.node": rclpy_node_mod,
        "rclpy.parameter": rclpy_param_mod,
        "rclpy.utilities": rclpy_util_mod,
        "rclpy.qos": rclpy_qos_mod,
        "as2_python_api": as2_mod,
        "as2_python_api.drone_interface": as2_di_mod,
        "as2_python_api.modules": as2_modules_mod,
        "as2_python_api.modules.motion_reference_handler_module": as2_mrh_mod,
        "cbba_msgs": cbba_msgs_mod,
        "cbba_msgs.msg": cbba_msgs_msg_mod,
    }
    for k, v in stubs.items():
        sys.modules[k] = v

    pkg_root = str(Path(__file__).resolve().parents[1])
    if pkg_root not in sys.path:
        sys.path.insert(0, pkg_root)

    if "cbba_control.decentralized_node" in sys.modules:
        del sys.modules["cbba_control.decentralized_node"]
    return importlib.import_module("cbba_control.decentralized_node")


def test_sim_time_and_boot_markers():
    clock = _FakeClock(0)
    mod = _load_module(clock=clock)
    node = mod.DecentralizedSwarmNode("drone0", 2)

    overrides = {p.name: p.value for p in node._parameter_overrides}
    assert overrides.get("use_sim_time") is True
    assert node.boot_time is None
    assert node.boot_time_ns > 0

    clock.set_sec(42.5)
    node.main_loop()
    assert node.boot_time == pytest.approx(42.5)


def test_waiting_rejects_nan_and_accepts_origin_z():
    clock = _FakeClock(int(10 * 1e9))
    mod = _load_module(clock=clock)
    node = mod.DecentralizedSwarmNode("drone0", 1)

    node.drone.position = [float("nan"), float("nan"), float("nan")]
    node.main_loop()
    assert node.anchor_position is None
    assert node.current_state == node.STATE_WAITING

    node.drone.position = [0.0, 0.0, 0.2]
    node.main_loop()
    assert node.anchor_position == [0.0, 0.0]
    assert node.current_state == node.STATE_BIDDING


def test_stale_dead_peer_packet_does_not_wipe_live_or_done():
    clock = _FakeClock(int(50 * 1e9))
    mod = _load_module(clock=clock)
    node = mod.DecentralizedSwarmNode("drone0", 3)
    node.current_state = node.STATE_BIDDING
    node.dead_peers.add("drone2")

    node.winning_agents[0] = "drone1"
    node.my_bids[0] = 420.0
    node.winning_agents[1] = "DONE"
    node.my_bids[1] = 99999.0

    stale = _FakeCbbaPacket()
    stale.bidder_id = "drone1"
    stale.boot_time_ns = 100
    stale.seq_num = 1
    stale.state = node.STATE_BIDDING
    stale.task_ids = [0, 1]
    stale.prices = [300.0, 300.0]
    stale.winners = ["drone2", "drone2"]

    node.consensus_callback(stale)
    assert node.winning_agents[0] == "drone1"
    assert node.my_bids[0] == 420.0
    assert node.winning_agents[1] == "DONE"
    assert node.my_bids[1] == 99999.0


def test_zombie_self_assignment_ignored():
    clock = _FakeClock(int(50 * 1e9))
    mod = _load_module(clock=clock)
    node = mod.DecentralizedSwarmNode("drone0", 2)
    node.current_state = node.STATE_BIDDING
    node.bundle = []
    node.winning_agents[3] = "none"
    node.my_bids[3] = 0.0

    echo = _FakeCbbaPacket()
    echo.bidder_id = "drone1"
    echo.boot_time_ns = 100
    echo.seq_num = 1
    echo.state = node.STATE_BIDDING
    echo.task_ids = [3]
    echo.prices = [410.0]
    echo.winners = ["drone0"]

    node.consensus_callback(echo)
    assert node.winning_agents[3] == "none"
    assert node.my_bids[3] == 0.0


def test_cascade_release_in_build_bundle():
    clock = _FakeClock(int(50 * 1e9))
    mod = _load_module(clock=clock)
    node = mod.DecentralizedSwarmNode("drone0", 2)
    node.drone.position = [-4.0, -2.0, 0.2]
    node.anchor_position = [-4.0, -2.0]

    # Pre-populate a 3-task bundle where the first task was outbid by drone1
    node.bundle = [0, 1, 2]
    node.winning_agents[0] = "drone1"
    node.my_bids[0] = 999.0
    node.winning_agents[1] = "drone0"
    node.my_bids[1] = 350.0
    node.winning_agents[2] = "drone0"
    node.my_bids[2] = 300.0
    # Mark all other tasks DONE so build_bundle only considers releasing/rebidding 1, 2
    for j in range(3, node.num_tasks):
        node.winning_agents[j] = "DONE"
        node.my_bids[j] = 99999.0

    # Block task 2 by drone1 with high bid; verify cascade released task 1 & rebuilt cleanly
    node.winning_agents[2] = "drone0"
    node.build_bundle()
    assert 0 not in node.bundle
    for t in node.bundle:
        assert node.winning_agents[t] == "drone0"
    for i in range(node.num_tasks):
        if node.winning_agents[i] == "drone0":
            assert i in node.bundle


def test_ten_drone_convergence_and_death_rescue():
    clock = _FakeClock(int(10 * 1e9))
    bus = []
    mod = _load_module(bus=bus, clock=clock)

    spawns = [
        (-4.0, -2.0), (-2.0, -2.0), (0.0, -2.0), (2.0, -2.0), (4.0, -2.0),
        (-4.0, 2.0), (-2.0, 2.0), (0.0, 2.0), (2.0, 2.0), (4.0, 2.0),
    ]
    nodes = {}
    for idx, (x, y) in enumerate(spawns):
        d_id = f"drone{idx}"
        n = mod.DecentralizedSwarmNode(d_id, 10)
        n.drone.position = [x, y, 0.2]
        # Keep mock mission thread alive until aborted, simulating active flight
        n.execute_mission = lambda node=n: node.abort_mission_event.wait(timeout=5.0)
        nodes[d_id] = n

    def step_swarm(num_ticks, active_ids=None):
        t = clock.now().nanoseconds / 1e9
        ids = active_ids if active_ids is not None else list(nodes.keys())
        for _ in range(num_ticks):
            t += 0.5
            clock.set_sec(t)
            bus.clear()
            for d_id in ids:
                nodes[d_id].main_loop()
            packets = list(bus)
            for pkt in packets:
                for d_id in ids:
                    nodes[d_id].consensus_callback(pkt)

    # Phase 1: Initial 10-drone convergence
    step_swarm(40)

    for d_id, n in nodes.items():
        assert n.current_state in (n.STATE_EXECUTING, n.STATE_DONE), f"{d_id} stuck in {n.current_state}"

    # Verify global consensus & no duplicate claims
    ref_winners = nodes["drone0"].winning_agents
    claimed = {}
    for d_id, n in nodes.items():
        assert n.winning_agents == ref_winners, f"{d_id} disagreed on winners"
        for task in n.bundle:
            assert task not in claimed, f"Duplicate task {task} in {claimed[task]} and {d_id}"
            assert n.winning_agents[task] == d_id
            claimed[task] = d_id
    assert len(claimed) >= 30
    assert sum(1 for w in ref_winners if w != "none") == len(claimed)

    # Phase 2: drone3 dies (STATE_EMERGENCY) -> remaining 9 drones rescue its tasks
    dead = nodes["drone3"]
    rescued_targets = list(dead.bundle)
    assert len(rescued_targets) > 0
    dead.current_state = dead.STATE_EMERGENCY
    dead._release_my_tasks()
    bus.clear()
    dead.broadcast_packet()
    emerg_pkts = list(bus)

    alive_ids = [d for d in nodes if d != "drone3"]
    for pkt in emerg_pkts:
        for d_id in alive_ids:
            nodes[d_id].consensus_callback(pkt)

    # Advance watchdog + re-auction
    clock.set_sec(clock.now().nanoseconds / 1e9 + 1.0)
    for d_id in alive_ids:
        nodes[d_id].watchdog_loop()
    step_swarm(50, active_ids=alive_ids)

    ref_after = nodes["drone0"].winning_agents
    claimed_after = {}
    for d_id in alive_ids:
        n = nodes[d_id]
        assert n.current_state in (n.STATE_EXECUTING, n.STATE_DONE), f"{d_id} stuck after rescue in {n.current_state}"
        assert n.winning_agents == ref_after
        assert "drone3" not in ref_after
        for task in n.bundle:
            assert task not in claimed_after
            assert ref_after[task] == d_id
            claimed_after[task] = d_id

    rescued_count = sum(1 for t in rescued_targets if ref_after[t] in alive_ids)
    assert rescued_count > 0, f"No sectors rescued from dead drone3: {rescued_targets}"

    for n in nodes.values():
        n.abort_mission_event.set()

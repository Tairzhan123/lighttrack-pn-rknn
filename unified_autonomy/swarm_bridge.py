"""Swarm CBBA mission coordinator bridge with TARGET_CLAIMED & COMMS_ISOLATED handling."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Sequence, Set, Tuple

from unified_autonomy.config import SwarmConfig
from unified_autonomy.types import CommsState, MissionTask, TaskType, Vec3


@dataclass
class PeerSnapshot:
    drone_id: str
    position: Vec3
    battery_pct: float
    last_seen_ts: float
    alive: bool = True
    claimed_targets: Set[str] = field(default_factory=set)
    completed_tasks: Set[str] = field(default_factory=set)
    assigned_tasks: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class TargetClaim:
    target_id: str
    drone_id: str
    position: Vec3
    timestamp: float
    completed: bool = False


class SwarmMissionBridge:
    """Decentralized CBBA-compatible mission allocation and deconfliction layer.

    Key behaviors:
    - Allocates AREA_SECTOR and POINT_TARGET tasks across known alive drones using
      deterministic greedy CBBA-style marginal utility (distance + battery + priority).
    - Distinguishes single-peer loss (re-allocates dead peer's remaining tasks) from
      total mesh jamming (all peers silent > comms_isolated_timeout_s -> COMMS_ISOLATED:
      freezes local bundle so isolated drones do NOT steal each other's sectors).
    - Deduplicates detected targets within claim_cluster_radius_m via TARGET_CLAIMED.
    """

    def __init__(
        self,
        drone_id: str,
        drone_index: int = 0,
        cfg: Optional[SwarmConfig] = None,
        claim_cluster_radius_m: float = 15.0,
    ) -> None:
        self.drone_id = drone_id
        self.drone_index = max(0, int(drone_index))
        self.cfg = cfg or SwarmConfig()
        self.claim_cluster_radius_m = float(claim_cluster_radius_m)

        self.comms_state: CommsState = CommsState.MESH_OK
        self.tasks: Dict[str, MissionTask] = {}
        self.completed_task_ids: Set[str] = set()
        self.peers: Dict[str, PeerSnapshot] = {}
        self.target_claims: Dict[str, TargetClaim] = {}

        self._assigned_bundle: List[str] = []
        self._last_any_peer_rx_ts: Optional[float] = None
        self._converged: bool = False

    def load_mission_tasks(self, tasks: Sequence[MissionTask]) -> None:
        for task in tasks:
            self.tasks[task.task_id] = task
        self._converged = False

    def update_peer(
        self,
        peer_id: str,
        position: Vec3,
        battery_pct: float,
        now: float,
        alive: bool = True,
        completed_tasks: Sequence[str] = (),
    ) -> None:
        if peer_id == self.drone_id:
            return
        prev = self.peers.get(peer_id)
        if prev is None:
            prev = PeerSnapshot(
                drone_id=peer_id,
                position=position,
                battery_pct=battery_pct,
                last_seen_ts=now,
                alive=alive,
            )
            self.peers[peer_id] = prev
        else:
            prev.position = position
            prev.battery_pct = battery_pct
            prev.last_seen_ts = now
            prev.alive = alive
        prev.completed_tasks.update(completed_tasks)
        self.completed_task_ids.update(completed_tasks)
        if alive:
            self._last_any_peer_rx_ts = now
            self.comms_state = CommsState.MESH_OK

    def report_peer_emergency(self, peer_id: str) -> None:
        if peer_id in self.peers:
            self.peers[peer_id].alive = False
            self._converged = False

    def register_peer_target_claim(self, claim: TargetClaim) -> None:
        existing = self.target_claims.get(claim.target_id)
        if existing is None or claim.timestamp < existing.timestamp or (
            claim.timestamp == existing.timestamp and claim.drone_id < existing.drone_id
        ):
            self.target_claims[claim.target_id] = claim
            if claim.drone_id in self.peers:
                self.peers[claim.drone_id].claimed_targets.add(claim.target_id)

    def try_claim_target(
        self,
        target_id: str,
        world_pos: Optional[Vec3],
        now: float,
    ) -> bool:
        """Attempt to claim a detected target; prevents duplicate engagement by two drones."""
        # Check cluster conflict with another drone's existing active claim.
        if world_pos is not None and world_pos.is_finite():
            for existing in self.target_claims.values():
                if existing.drone_id == self.drone_id:
                    continue
                if existing.position.is_finite() and existing.position.distance_xy(world_pos) <= self.claim_cluster_radius_m:
                    return False

        existing_exact = self.target_claims.get(target_id)
        if existing_exact is not None and existing_exact.drone_id != self.drone_id:
            return False

        pos = world_pos if world_pos is not None else Vec3(0.0, 0.0, 0.0)
        self.target_claims[target_id] = TargetClaim(
            target_id=target_id,
            drone_id=self.drone_id,
            position=pos,
            timestamp=now,
            completed=False,
        )
        return True

    def claimed_positions_by_others(self) -> List[Vec3]:
        return [
            c.position
            for c in self.target_claims.values()
            if c.drone_id != self.drone_id and c.position.is_finite()
        ]

    def mark_task_completed(self, task_id: str) -> None:
        self.completed_task_ids.add(task_id)
        if task_id in self._assigned_bundle:
            self._assigned_bundle.remove(task_id)
        if task_id in self.target_claims:
            old = self.target_claims[task_id]
            self.target_claims[task_id] = TargetClaim(
                target_id=old.target_id,
                drone_id=old.drone_id,
                position=old.position,
                timestamp=old.timestamp,
                completed=True,
            )

    def _evaluate_comms(self, now: float) -> Tuple[CommsState, List[str]]:
        """Differentiate single-peer failure from full RF mesh isolation."""
        if not self.peers:
            return CommsState.MESH_OK, []

        stale_peers = [
            pid
            for pid, p in self.peers.items()
            if p.alive and (now - p.last_seen_ts) > self.cfg.peer_dead_timeout_s
        ]
        all_silent = (
            self._last_any_peer_rx_ts is not None
            and (now - self._last_any_peer_rx_ts) > self.cfg.comms_isolated_timeout_s
            and all(
                (not p.alive) or ((now - p.last_seen_ts) > self.cfg.comms_isolated_timeout_s)
                for p in self.peers.values()
            )
        )
        if all_silent:
            self.comms_state = CommsState.COMMS_ISOLATED
            return self.comms_state, []

        self.comms_state = CommsState.MESH_OK
        newly_dead: List[str] = []
        for pid in stale_peers:
            self.peers[pid].alive = False
            newly_dead.append(pid)
        return self.comms_state, newly_dead

    def _bid_score(
        self,
        agent_pos: Vec3,
        agent_cum_dist: float,
        agent_battery: float,
        task: MissionTask,
        bundle_len: int,
    ) -> float:
        arrival_dist = agent_cum_dist + agent_pos.distance_xy(task.position)
        base = 500.0 + task.priority * 100.0
        if task.task_type == TaskType.POINT_TARGET:
            base += self.cfg.target_priority_bonus
        battery_term = max(0.0, (agent_battery - 20.0)) * 0.5
        load_penalty = bundle_len * 35.0
        return base + battery_term - arrival_dist - load_penalty

    def step_allocation(
        self,
        now: float,
        self_pos: Vec3,
        self_battery_pct: float,
    ) -> List[MissionTask]:
        """Run deterministic CBBA-aligned allocation (or preserve bundle if COMMS_ISOLATED)."""
        comms, newly_dead = self._evaluate_comms(now)
        if newly_dead:
            self._converged = False

        # In COMMS_ISOLATED, freeze existing local bundle (filter completed only)
        # so isolated drones never steal alive peers' sectors.
        if comms == CommsState.COMMS_ISOLATED and self._assigned_bundle:
            self._assigned_bundle = [
                tid
                for tid in self._assigned_bundle
                if tid not in self.completed_task_ids and tid in self.tasks
            ]
            self._converged = True
            return [self.tasks[tid] for tid in self._assigned_bundle]

        # Collect active participants (self + alive peers), sorted deterministically.
        agents: Dict[str, Tuple[Vec3, float]] = {
            self.drone_id: (self_pos, self_battery_pct)
        }
        for pid, peer in self.peers.items():
            if peer.alive:
                agents[pid] = (peer.position, peer.battery_pct)

        remaining = [
            t
            for tid, t in sorted(self.tasks.items())
            if tid not in self.completed_task_ids
        ]

        bundles: Dict[str, List[str]] = {aid: [] for aid in agents}
        agent_cur_pos: Dict[str, Vec3] = {aid: pos for aid, (pos, _) in agents.items()}
        agent_cum_dist: Dict[str, float] = {aid: 0.0 for aid in agents}

        # Greedy marginal-gain assignment matching time-discounted CBBA consensus.
        unassigned = list(remaining)
        while unassigned:
            best_pair: Optional[Tuple[float, str, MissionTask]] = None
            for task in unassigned:
                for aid in sorted(agents.keys()):
                    _, batt = agents[aid]
                    score = self._bid_score(
                        agent_cur_pos[aid],
                        agent_cum_dist[aid],
                        batt,
                        task,
                        len(bundles[aid]),
                    )
                    if best_pair is None or score > best_pair[0] + 1e-6 or (
                        abs(score - best_pair[0]) <= 1e-6 and aid < best_pair[1]
                    ):
                        best_pair = (score, aid, task)
            if best_pair is None:
                break
            _, winner, chosen_task = best_pair
            agent_cum_dist[winner] += agent_cur_pos[winner].distance_xy(chosen_task.position)
            bundles[winner].append(chosen_task.task_id)
            agent_cur_pos[winner] = chosen_task.position
            unassigned.remove(chosen_task)

        self._assigned_bundle = bundles.get(self.drone_id, [])
        for pid, peer in self.peers.items():
            peer.assigned_tasks = bundles.get(pid, [])
        self._converged = True
        return [self.tasks[tid] for tid in self._assigned_bundle]

    @property
    def is_converged(self) -> bool:
        return self._converged

    @property
    def current_task(self) -> Optional[MissionTask]:
        for tid in self._assigned_bundle:
            if tid not in self.completed_task_ids and tid in self.tasks:
                return self.tasks[tid]
        return None

    @property
    def remaining_tasks(self) -> List[MissionTask]:
        return [
            self.tasks[tid]
            for tid in self._assigned_bundle
            if tid not in self.completed_task_ids and tid in self.tasks
        ]

    def neighbor_positions(self) -> Dict[str, Vec3]:
        return {
            pid: peer.position
            for pid, peer in self.peers.items()
            if peer.alive and peer.position.is_finite()
        }

    def transit_altitude_m(
        self, base_alt_m: float, layer_step_m: float, num_layers: int
    ) -> float:
        layers = max(1, int(num_layers))
        return base_alt_m + (self.drone_index % layers) * layer_step_m

"""Obstacle Avoidance Policy Supervisor bridging high_alt_drone_ws and LightTrack/PN."""
from __future__ import annotations

from typing import Optional

from unified_autonomy.config import ObstacleAvoidanceConfig
from unified_autonomy.types import (
    MissionState,
    OAPolicy,
    OAPolicyDirective,
    TerminalSubState,
)


class ObstacleAvoidancePolicySupervisor:
    """Selects safe obstacle avoidance policy based on Mission HFSM and target range.

    Prevents the critical integration hazard where front dToF (3.2 m braking) or
    front-camera optical-flow TTC triggers EMERGENCY_HOLD on the target itself during
    terminal PN attack.
    """

    def __init__(self, cfg: Optional[ObstacleAvoidanceConfig] = None) -> None:
        self.cfg = cfg or ObstacleAvoidanceConfig()

    def evaluate(
        self,
        mission_state: MissionState,
        terminal_substate: TerminalSubState,
        estimated_target_range_m: Optional[float],
    ) -> OAPolicyDirective:
        if mission_state == MissionState.TERMINAL_TRACK_PN:
            in_commit_range = (
                estimated_target_range_m is not None
                and estimated_target_range_m <= self.cfg.terminal_inhibit_range_m
            )
            if terminal_substate == TerminalSubState.LT_COORDINATE or in_commit_range:
                return OAPolicyDirective(
                    policy=OAPolicy.INHIBIT_FRONT,
                    front_dtof_enabled=False,
                    front_cam_ttc_enabled=False,
                    side_dtof_enabled=False,
                    min_agl_floor_m=0.0,
                    allow_hold_stop=False,
                    neighbor_repulsion_radius_m=0.0,
                )
            return OAPolicyDirective(
                policy=OAPolicy.SOFT_CORRIDOR,
                front_dtof_enabled=False,
                front_cam_ttc_enabled=False,
                side_dtof_enabled=True,
                min_agl_floor_m=self.cfg.soft_corridor_min_agl_m,
                allow_hold_stop=False,
                neighbor_repulsion_radius_m=self.cfg.neighbor_repulsion_radius_m,
            )

        return OAPolicyDirective(
            policy=OAPolicy.FULL,
            front_dtof_enabled=True,
            front_cam_ttc_enabled=True,
            side_dtof_enabled=True,
            min_agl_floor_m=self.cfg.soft_corridor_min_agl_m,
            allow_hold_stop=True,
            neighbor_repulsion_radius_m=self.cfg.neighbor_repulsion_radius_m,
        )

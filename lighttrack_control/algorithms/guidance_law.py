"""Pure Proportional Navigation guidance law (no asyncio, EventBus, or SystemState)."""

import math


class ProportionalNavigationLaw:
    """Stateless-interface PN acceleration law with time-to-go estimation and slew limits."""

    def __init__(
        self,
        *,
        n_lat=3.0,
        n_vert=3.0,
        base_acceleration=3.0,
        sprint_acceleration=5.5,
        drag_coeff=0.020,
        max_a_lon_rate=25.0,
        max_a_z_rate=15.0,
        max_a_lat=12.0,
        max_a_lon=10.0,
        min_a_z=-6.5,
        max_a_z=10.0,
        config=None,
    ):
        if config is not None:
            n_lat = config.n_lat
            n_vert = config.n_vert
            base_acceleration = config.base_acceleration
            sprint_acceleration = config.sprint_acceleration
            drag_coeff = config.drag_coeff
            max_a_lon_rate = config.max_a_lon_rate
            max_a_z_rate = config.max_a_z_rate
            max_a_lat = config.max_a_lat
            max_a_lon = config.max_a_lon
            min_a_z = config.min_a_z
            max_a_z = config.max_a_z
        self.n_lat = float(n_lat)
        self.n_vert = float(n_vert)
        self.base_acceleration = float(base_acceleration)
        self.sprint_acceleration = float(sprint_acceleration)
        self.drag_coeff = float(drag_coeff)
        self.max_a_lon_rate = float(max_a_lon_rate)
        self.max_a_z_rate = float(max_a_z_rate)
        self.max_a_lat = float(max_a_lat)
        self.max_a_lon = float(max_a_lon)
        self.min_a_z = float(min_a_z)
        self.max_a_z = float(max_a_z)
        self.reset()

    def reset(self):
        self.t_go_initialized = False
        self.smoothed_t_go = 30.0
        self.smoothed_a_lon = 0.0
        self.smoothed_a_z = 0.0
        self.last_loop_time = None

    def compute(
        self,
        *,
        now,
        lambda_dot_yaw,
        lambda_dot_pitch,
        vc_estimate,
        smoothed_scale,
        scale_rate,
        scale_valid=True,
    ):
        """Compute bounded lateral, longitudinal, and vertical acceleration commands."""
        dt_loop = 0.05 if self.last_loop_time is None else max(0.001, float(now) - self.last_loop_time)

        if not scale_valid:
            self.t_go_initialized = False
            self.smoothed_t_go = 30.0
        elif scale_rate > 0.5 and smoothed_scale > 10.0:
            current_t_go = min(smoothed_scale / scale_rate, 99.0)
            if not self.t_go_initialized:
                self.smoothed_t_go = current_t_go
                self.t_go_initialized = True
            else:
                if current_t_go > self.smoothed_t_go + 5.0:
                    current_t_go = self.smoothed_t_go + 5.0
                alpha = 0.3
                self.smoothed_t_go = self.smoothed_t_go * (1.0 - alpha) + current_t_go * alpha
        else:
            if self.t_go_initialized:
                self.smoothed_t_go -= dt_loop
            else:
                self.smoothed_t_go = 30.0
            if self.smoothed_t_go > 100.0:
                self.smoothed_t_go = 99.0

        t_go = max(0.1, min(99.0, self.smoothed_t_go))
        a_lat = max(-self.max_a_lat, min(self.max_a_lat, self.n_lat * vc_estimate * lambda_dot_yaw))
        raw_a_z = self.n_vert * vc_estimate * lambda_dot_pitch

        drag_comp = self.drag_coeff * (vc_estimate ** 2)
        target_a_lon = (self.sprint_acceleration if t_go < 2.0 else self.base_acceleration) + drag_comp

        if self.last_loop_time is not None:
            max_delta_z = self.max_a_z_rate * dt_loop
            delta_z = raw_a_z - self.smoothed_a_z
            if abs(delta_z) > max_delta_z:
                self.smoothed_a_z += math.copysign(max_delta_z, delta_z)
            else:
                self.smoothed_a_z = raw_a_z

            max_delta_lon = self.max_a_lon_rate * dt_loop
            delta_lon = target_a_lon - self.smoothed_a_lon
            if abs(delta_lon) > max_delta_lon:
                self.smoothed_a_lon += math.copysign(max_delta_lon, delta_lon)
            else:
                self.smoothed_a_lon = target_a_lon
        else:
            self.smoothed_a_z = raw_a_z
            self.smoothed_a_lon = target_a_lon

        self.last_loop_time = float(now)
        a_z = max(self.min_a_z, min(self.max_a_z, self.smoothed_a_z))
        self.smoothed_a_z = a_z
        self.smoothed_a_lon = max(0.5, min(self.max_a_lon, self.smoothed_a_lon))

        return {
            "a_lat": a_lat,
            "smoothed_a_lon": self.smoothed_a_lon,
            "a_z": a_z,
            "t_go": t_go,
            "dt_loop": dt_loop,
            "raw_a_z": raw_a_z,
            "target_a_lon": target_a_lon,
            "drag_comp": drag_comp,
        }

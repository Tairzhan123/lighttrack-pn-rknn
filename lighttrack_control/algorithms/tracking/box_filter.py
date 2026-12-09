"""Log-size Joseph-form Kalman BoxFilter ported from RV1106 (zero filterpy/OpenCV deps)."""

from dataclasses import dataclass
import math


@dataclass
class FilterCorrection:
    innovation: float = 0.0
    variance: float = 0.0
    gain: float = 0.0
    velocity_gain: float = 0.0
    nis: float = 0.0


@dataclass(frozen=True)
class FilterSnapshot:
    position: float
    velocity: float
    p00: float
    p01: float
    p11: float


@dataclass(frozen=True)
class BoxEstimate:
    x: float
    y: float
    width: float
    height: float


class PositionFilter:
    """1D constant-velocity Kalman filter with Joseph-form covariance and robust mode."""

    def __init__(
        self,
        acceleration_std=80.0,
        initial_position_variance=4.0,
        initial_velocity_variance=400.0,
        minimum_measurement_variance=0.25,
    ):
        self.acceleration_std = float(acceleration_std)
        self.initial_position_variance = float(initial_position_variance)
        self.initial_velocity_variance = float(initial_velocity_variance)
        self.minimum_measurement_variance = float(minimum_measurement_variance)
        self.position = 0.0
        self.velocity = 0.0
        self.p00 = self.initial_position_variance
        self.p01 = 0.0
        self.p11 = self.initial_velocity_variance
        self.last_correction = FilterCorrection()

    def snapshot(self):
        return FilterSnapshot(self.position, self.velocity, self.p00, self.p01, self.p11)

    def reset(self, position):
        self.last_correction = FilterCorrection()
        self.position = float(position)
        self.velocity = 0.0
        self.p00 = self.initial_position_variance
        self.p01 = 0.0
        self.p11 = self.initial_velocity_variance

    def shift(self, delta, extra_variance=0.0):
        self.position += float(delta)
        self.p00 += max(0.0, float(extra_variance))

    def predict(self, dt):
        return self.position + self.velocity * float(dt)

    def predict_variance(self, dt):
        dt = max(0.001, min(0.5, float(dt)))
        dt2 = dt * dt
        q = self.acceleration_std * self.acceleration_std
        return max(0.0, self.p00 + 2.0 * dt * self.p01 + dt2 * self.p11 + 0.25 * q * dt2 * dt2)

    def correct(self, measurement, dt, variance):
        return self._correct_internal(measurement, dt, variance, robust=False, gate_sigma=3.0)

    def correct_robust(self, measurement, dt, variance, gate_sigma=3.0):
        return self._correct_internal(measurement, dt, variance, robust=True, gate_sigma=gate_sigma)

    def _correct_internal(self, measurement, dt, variance, *, robust, gate_sigma):
        dt = max(0.001, min(0.5, float(dt)))
        variance = max(self.minimum_measurement_variance, float(variance))

        d2 = dt * dt
        q = self.acceleration_std * self.acceleration_std
        a = self.p00 + 2.0 * dt * self.p01 + d2 * self.p11 + 0.25 * q * d2 * d2
        b = self.p01 + dt * self.p11 + 0.5 * q * d2 * dt
        c = self.p11 + q * d2

        predicted = self.predict(dt)
        innovation = float(measurement) - predicted
        denom = max(1e-12, a + variance)
        base_nis = (innovation * innovation) / denom

        effective_variance = variance
        if robust:
            gate2 = gate_sigma * gate_sigma
            innovation2 = innovation * innovation
            if innovation2 > gate2 * denom:
                effective_variance = variance * math.sqrt(innovation2 / denom) / max(1e-6, gate_sigma)
        elif innovation * innovation > 9.0 * denom:
            a += 0.25 * innovation * innovation
            c += q

        s_eff = max(1e-12, a + effective_variance)
        k0 = a / s_eff
        k1 = b / s_eff

        self.last_correction = FilterCorrection(
            innovation=innovation,
            variance=effective_variance,
            gain=k0,
            velocity_gain=k1,
            nis=base_nis,
        )
        self.position = predicted + k0 * innovation
        self.velocity += k1 * innovation

        # Joseph form P+ = (I - KH) P- (I - KH)^T + K R K^T
        u = 1.0 - k0
        self.p00 = max(0.0, u * u * a + k0 * k0 * effective_variance)
        self.p01 = u * (b - k1 * a) + k0 * k1 * effective_variance
        self.p11 = max(0.001, c - 2.0 * k1 * b + k1 * k1 * (a + effective_variance))
        return self.position


class BoxFilter:
    """Block-diagonal 8-state [x, vx, y, vy, log(w), v_log(w), log(h), v_log(h)] filter.

    Unlike naive linear Kalman box filters, ``predict(dt)`` extrapolates ONLY
    the center ``(x, y)`` while holding scale at the last corrected posterior
    to avoid positive-feedback bbox inflation across consecutive search crops.
    """

    def __init__(self):
        self.x = PositionFilter(80.0, 4.0, 400.0, 0.25)
        self.y = PositionFilter(80.0, 4.0, 400.0, 0.25)
        self.log_width = PositionFilter(0.5, 0.0004, 0.04, 0.0001)
        self.log_height = PositionFilter(0.5, 0.0004, 0.04, 0.0001)
        self.initialized = False

    def reset(self, x, y, width, height):
        self.x.reset(x)
        self.y.reset(y)
        self.log_width.reset(math.log(max(1.0, float(width))))
        self.log_height.reset(math.log(max(1.0, float(height))))
        self.initialized = True

    def reset_size(self, width, height):
        self.log_width.reset(math.log(max(1.0, float(width))))
        self.log_height.reset(math.log(max(1.0, float(height))))

    def apply_egomotion_shift(self, dx, dy):
        if not self.initialized:
            return
        sigma_eps = 0.03 * math.hypot(dx, dy) + 1.5
        var = sigma_eps * sigma_eps
        self.x.shift(dx, extra_variance=var)
        self.y.shift(dy, extra_variance=var)

    def predict(self, dt):
        return BoxEstimate(
            x=self.x.predict(dt),
            y=self.y.predict(dt),
            width=math.exp(self.log_width.position),
            height=math.exp(self.log_height.position),
        )

    def predict_center_variance(self, dt):
        return self.x.predict_variance(dt), self.y.predict_variance(dt)

    def correct(
        self,
        x,
        y,
        width,
        height,
        dt,
        center_variance,
        log_size_variance,
        *,
        scale_gate_sigma=3.0,
    ):
        return BoxEstimate(
            x=self.x.correct(x, dt, center_variance),
            y=self.y.correct(y, dt, center_variance),
            width=math.exp(
                self.log_width.correct_robust(
                    math.log(max(1.0, float(width))),
                    dt,
                    log_size_variance,
                    scale_gate_sigma,
                )
            ),
            height=math.exp(
                self.log_height.correct_robust(
                    math.log(max(1.0, float(height))),
                    dt,
                    log_size_variance,
                    scale_gate_sigma,
                )
            ),
        )

    def snapshots(self):
        return (
            self.x.snapshot(),
            self.y.snapshot(),
            self.log_width.snapshot(),
            self.log_height.snapshot(),
        )

    def corrections(self):
        return (
            self.x.last_correction,
            self.y.last_correction,
            self.log_width.last_correction,
            self.log_height.last_correction,
        )

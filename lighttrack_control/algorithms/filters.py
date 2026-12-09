"""Angular and scale filters with capture-time-aligned delayed corrections."""
import bisect
import math
import numpy as np


class ContinuousEKF:
    def __init__(self, process_noise=0.001, measurement_noise=0.1, max_history=150):
        self.base_process_noise = process_noise
        self.measurement_noise = measurement_noise
        self.max_history = max_history
        self.reset()

    def reset(self):
        self.x = np.zeros((2, 1))
        self.P = np.eye(2)
        self.R = np.array([[self.measurement_noise]])
        self.H = np.array([[1., 0.]])
        self.history = []
        self.last_measurement_time = float('-inf')

    def set_time(self, timestamp):
        if not self.history:
            self.history.append(dict(t=timestamp, dt=0., omega=0.,
                                     x=self.x.copy(), P=self.P.copy()))

    def covers(self, timestamp):
        return bool(self.history and self.history[0]['t'] <= timestamp <= self.history[-1]['t'])

    def _propagate(self, x, P, dt, omega):
        F = np.array([[1., dt], [0., 1.]])
        Q = self.base_process_noise*np.array([[dt**3/3., dt**2/2.], [dt**2/2., dt]])
        predicted = F @ x
        predicted[0, 0] -= omega*dt
        return predicted, F @ P @ F.T + Q

    def predict(self, dt, current_time, omega=0.0):
        if not math.isfinite(dt) or dt <= 0:
            return
        if self.history and current_time <= self.history[-1]['t']:
            return
        self.set_time(current_time-dt)
        dt = current_time-self.history[-1]['t']
        self.x, self.P = self._propagate(self.x, self.P, dt, omega)
        self.history.append(dict(t=current_time, dt=dt, omega=omega,
                                 x=self.x.copy(), P=self.P.copy()))
        if len(self.history) > self.max_history:
            self.history.pop(0)

    def delayed_update(self, z, t_capture):
        # No endpoint clamping: a correction needs a real prediction interval.
        if not self.covers(t_capture) or t_capture <= self.last_measurement_time:
            return None
        keys = [h['t'] for h in self.history]
        idx = bisect.bisect_left(keys, t_capture)
        if self.history[idx]['t'] != t_capture:
            previous, following = self.history[idx-1], self.history[idx]
            dt = t_capture-previous['t']
            x, P = self._propagate(previous['x'], previous['P'], dt, following['omega'])
            self.history.insert(idx, dict(t=t_capture, dt=dt, omega=following['omega'], x=x, P=P))
            following['dt'] = following['t']-t_capture
        x, P = self.history[idx]['x'].copy(), self.history[idx]['P'].copy()
        residual = z-x[0, 0]
        S = P[0, 0]+self.R[0, 0]
        nis = float(residual*residual/S)
        K = P[:, :1]/S
        x = x+K*residual
        P = P-K @ P[:1, :]
        self.history[idx]['x'], self.history[idx]['P'] = x.copy(), P.copy()
        for i in range(idx+1, len(self.history)):
            entry = self.history[i]
            x, P = self._propagate(x, P, entry['dt'], entry['omega'])
            entry['x'], entry['P'] = x.copy(), P.copy()
        self.x, self.P = x.copy(), P.copy()
        self.last_measurement_time = t_capture
        if len(self.history) > self.max_history:
            self.history = self.history[-self.max_history:]
        return nis

    def get_state(self):
        return self.x[0, 0], self.x[1, 0]


class PixelScaleEKF:
    """Упрощенный фильтр для сглаживания площади рамки и получения scale_rate"""
    def __init__(self, process_noise=2.0):
        self.x = np.zeros((2, 1))
        self.P = np.eye(2) * 100.0
        self.base_process_noise = process_noise
        self.H = np.array([[1.0, 0.0]])
        self.F = np.eye(2)
        self.initialized = False

    def predict(self, dt):
        if dt <= 0.0001: 
            dt = 0.0001
        self.F[0, 1] = dt
        Q = np.array([
            [(self.base_process_noise * dt**3)/3, (self.base_process_noise * dt**2)/2],
            [(self.base_process_noise * dt**2)/2, self.base_process_noise * dt]
        ])
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + Q

    def update(self, size_px):
        z = np.array([[size_px]])
        R_adaptive = np.array([[max(5.0, size_px * 0.2)]])
        y = z - (self.H @ self.x)
        S = self.H @ self.P @ self.H.T + R_adaptive
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(2) - K @ self.H) @ self.P
        self.initialized = True

    def get_state(self):
        return max(self.x[0, 0], 1.0), self.x[1, 0]

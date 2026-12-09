"""Shared calibrated pinhole geometry (pure NumPy Brown-Conrady model, zero OpenCV)."""

from dataclasses import dataclass
import math
import numpy as np


def _distort_normalized(x, y, k1, k2, p1, p2, k3):
    """Apply OpenCV 5-parameter Brown-Conrady distortion to normalized camera coords."""
    r2 = x * x + y * y
    r4 = r2 * r2
    r6 = r4 * r2
    radial = 1.0 + k1 * r2 + k2 * r4 + k3 * r6
    x_d = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
    y_d = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
    return x_d, y_d


def _undistort_normalized(x_d, y_d, k1, k2, p1, p2, k3, *, max_iters=15, tol=1e-12):
    """Invert Brown-Conrady distortion via 2D Newton-Raphson to match cv2.undistortPoints."""
    x = x_d.astype(np.float64, copy=True)
    y = y_d.astype(np.float64, copy=True)
    if k1 == 0.0 and k2 == 0.0 and p1 == 0.0 and p2 == 0.0 and k3 == 0.0:
        return x, y

    for _ in range(max_iters):
        r2 = x * x + y * y
        r4 = r2 * r2
        radial = 1.0 + k1 * r2 + k2 * r4 + k3 * r4 * r2
        d_radial_dr2 = k1 + 2.0 * k2 * r2 + 3.0 * k3 * r4

        err_x = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x) - x_d
        err_y = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y - y_d
        if max(float(np.max(np.abs(err_x))), float(np.max(np.abs(err_y)))) < tol:
            break

        j_xx = radial + 2.0 * x * x * d_radial_dr2 + 2.0 * p1 * y + 6.0 * p2 * x
        j_xy = 2.0 * x * y * d_radial_dr2 + 2.0 * p1 * x + 2.0 * p2 * y
        j_yy = radial + 2.0 * y * y * d_radial_dr2 + 6.0 * p1 * y + 2.0 * p2 * x
        det = j_xx * j_yy - j_xy * j_xy
        valid = np.abs(det) > 1e-12
        if not np.any(valid):
            break

        dx = np.zeros_like(x)
        dy = np.zeros_like(y)
        dx[valid] = (j_yy[valid] * err_x[valid] - j_xy[valid] * err_y[valid]) / det[valid]
        dy[valid] = (-j_xy[valid] * err_x[valid] + j_xx[valid] * err_y[valid]) / det[valid]
        x -= dx
        y -= dy

    return x, y


@dataclass(frozen=True)
class CameraModel:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    distortion: tuple

    @classmethod
    def from_calibration(cls, calibration, width, height):
        p = calibration["projection_parameters"]
        d = calibration["distortion_parameters"]
        sx, sy = width / calibration["image_width"], height / calibration["image_height"]
        model = cls(
            width,
            height,
            p["fx"] * sx,
            p["fy"] * sy,
            p["cx"] * sx,
            p["cy"] * sy,
            tuple(float(d[key]) for key in ("k1", "k2", "p1", "p2", "k3")),
        )
        if (
            width <= 0
            or height <= 0
            or model.fx <= 0
            or model.fy <= 0
            or not all(
                math.isfinite(v)
                for v in (model.fx, model.fy, model.cx, model.cy, *model.distortion)
            )
        ):
            raise ValueError("Invalid camera calibration")
        if calibration.get("model_type", "PINHOLE").upper() != "PINHOLE":
            raise ValueError("Only PINHOLE calibration is supported")
        return model

    @property
    def matrix(self):
        return np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    @property
    def coefficients(self):
        return np.asarray(self.distortion, dtype=np.float64)

    def raw_box_visible(self, center, size):
        x, y = center
        w, h = size
        return (
            all(math.isfinite(v) for v in (x, y, w, h))
            and w > 0
            and h > 0
            and x - w / 2 >= 0
            and y - h / 2 >= 0
            and x + w / 2 <= self.width - 1
            and y + h / 2 <= self.height - 1
        )

    def _undistort_to_normalized(self, points):
        pixels = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        if len(pixels) == 0:
            return np.empty((0, 2), dtype=np.float64)
        x_d = (pixels[:, 0] - self.cx) / self.fx
        y_d = (pixels[:, 1] - self.cy) / self.fy
        k1, k2, p1, p2, k3 = self.distortion
        x, y = _undistort_normalized(x_d, y_d, k1, k2, p1, p2, k3)
        return np.column_stack((x, y))

    def undistort_pixels(self, points):
        """Raw pixels -> ideal pixels with the same runtime K, without clipping."""
        norm = self._undistort_to_normalized(points)
        if len(norm) == 0:
            return norm
        u = norm[:, 0] * self.fx + self.cx
        v = norm[:, 1] * self.fy + self.cy
        return np.column_stack((u, v))

    def distort_pixels(self, points):
        """Ideal pixels -> original distorted image, for drawing overlays."""
        pixels = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        if len(pixels) == 0:
            return np.empty((0, 2), dtype=np.float64)
        x = (pixels[:, 0] - self.cx) / self.fx
        y = (pixels[:, 1] - self.cy) / self.fy
        k1, k2, p1, p2, k3 = self.distortion
        x_d, y_d = _distort_normalized(x, y, k1, k2, p1, p2, k3)
        return np.column_stack((x_d * self.fx + self.cx, y_d * self.fy + self.cy))

    def measure_box(self, center, size):
        """Undistort a sampled raw-box boundary and measure its polygon area."""
        x, y = center
        w, h = size
        corners = np.array(
            [[x - w / 2, y - h / 2], [x + w / 2, y - h / 2], [x + w / 2, y + h / 2], [x - w / 2, y + h / 2]],
            dtype=np.float64,
        )
        t = np.arange(8, dtype=np.float64)[:, None] / 8
        boundary = np.concatenate([a + (b - a) * t for a, b in zip(corners, np.roll(corners, -1, axis=0))])
        ideal = self.undistort_pixels(np.vstack((center, boundary)))
        if not np.all(np.isfinite(ideal)):
            raise ValueError("Nonfinite undistorted box")
        contour = ideal[1:]
        relative = contour - ideal[0]
        area = 0.5 * abs(
            np.sum(relative[:, 0] * np.roll(relative[:, 1], -1) - relative[:, 1] * np.roll(relative[:, 0], -1))
        )
        if not math.isfinite(area) or area <= 0:
            raise ValueError("Invalid undistorted box area")
        return ideal[0], contour, float(area)

    def rotational_offset(self, target_pos, previous_attitude, current_attitude):
        """Predict a distorted pixel's movement for an upright forward camera."""
        if previous_attitude is None or current_attitude is None:
            return 0.0, 0.0
        if not all(math.isfinite(v) for v in (*target_pos[:2], *previous_attitude[:3], *current_attitude[:3])):
            return 0.0, 0.0
        if tuple(previous_attitude[:3]) == tuple(current_attitude[:3]):
            return 0.0, 0.0

        def rotation(attitude):
            roll, pitch, yaw = attitude[:3]
            cr, sr = math.cos(roll), math.sin(roll)
            cp, sp = math.cos(pitch), math.sin(pitch)
            cy, sy = math.cos(yaw), math.sin(yaw)
            return np.array(
                [
                    [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                    [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                    [-sp, cp * sr, cp * cr],
                ],
                dtype=np.float64,
            )

        pixel = np.asarray(target_pos[:2], dtype=np.float64).reshape(1, 2)
        xy = self._undistort_to_normalized(pixel)[0]
        camera_from_body = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
        relative = rotation(current_attitude).T @ rotation(previous_attitude)
        ray = camera_from_body @ relative @ camera_from_body.T @ np.array([xy[0], xy[1], 1.0])
        if not np.all(np.isfinite(ray)) or ray[2] <= 1e-6:
            return 0.0, 0.0
        ideal_x = (ray[0] / ray[2]) * self.fx + self.cx
        ideal_y = (ray[1] / ray[2]) * self.fy + self.cy
        projected = self.distort_pixels([[ideal_x, ideal_y]])[0]
        delta = projected - pixel[0]
        if not np.all(np.isfinite(delta)):
            return 0.0, 0.0
        return float(delta[0]), float(delta[1])

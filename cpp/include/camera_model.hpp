#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>

namespace lt {

struct Point2d {
    double x = 0.0;
    double y = 0.0;
};

struct BoxMeasurement {
    Point2d ideal_center{};
    double undistorted_area = 0.0;
    bool valid = false;
};

// Exact port of lighttrack_control/domain/geometry.py:roll_leveled_angles.
// Removes drone roll for an upright forward camera; returns {yaw_right_rad, pitch_up_rad}.
inline std::pair<double, double> roll_leveled_angles(double cx, double cy,
                                                     double fx, double fy,
                                                     double camera_cx, double camera_cy,
                                                     double roll) {
    const double x = (cx - camera_cx) / fx;
    const double y = (cy - camera_cy) / fy;
    const double c = std::cos(roll);
    const double s = std::sin(roll);
    return {std::atan2(c * x - s * y, 1.0), -std::atan2(s * x + c * y, 1.0)};
}

// Inverse of roll_leveled_angles for overlay projection.
inline Point2d roll_unleveled_pixel_offset(double yaw_angle, double pitch_angle,
                                           double fx, double fy, double roll) {
    const double x = std::tan(yaw_angle);
    const double y = -std::tan(pitch_angle);
    const double c = std::cos(roll);
    const double s = std::sin(roll);
    return {(c * x + s * y) * fx, (-s * x + c * y) * fy};
}

// Pure C++17 port of lighttrack_control/algorithms/camera.py (5-param Brown-Conrady pinhole).
class CameraModel {
public:
    int width = 1280;
    int height = 720;
    double fx = 1000.0;
    double fy = 1000.0;
    double cx = 640.0;
    double cy = 360.0;
    std::array<double, 5> dist{0.0, 0.0, 0.0, 0.0, 0.0};  // k1, k2, p1, p2, k3

    static CameraModel from_fov(int w, int h, double hfov_deg = 65.56) {
        CameraModel m;
        m.width = std::max(1, w);
        m.height = std::max(1, h);
        const double half_rad = (hfov_deg * 3.14159265358979323846 / 180.0) * 0.5;
        m.fx = static_cast<double>(m.width) / (2.0 * std::tan(half_rad));
        m.fy = m.fx;
        m.cx = static_cast<double>(m.width) * 0.5;
        m.cy = static_cast<double>(m.height) * 0.5;
        m.dist = {0.0, 0.0, 0.0, 0.0, 0.0};
        return m;
    }

    // Parses configs/camera.example.yaml style PINHOLE calibration file (zero external YAML lib).
    static bool from_yaml(const std::string& path, int runtime_w, int runtime_h, CameraModel& out) {
        std::ifstream f(path);
        if (!f) return false;

        double cal_w = 0.0, cal_h = 0.0;
        double p_fx = 0.0, p_fy = 0.0, p_cx = 0.0, p_cy = 0.0;
        std::array<double, 5> d{0.0, 0.0, 0.0, 0.0, 0.0};
        std::string line;
        while (std::getline(f, line)) {
            const size_t hash = line.find('#');
            if (hash != std::string::npos) line.resize(hash);
            const size_t colon = line.find(':');
            if (colon == std::string::npos) continue;
            auto trim = [](std::string s) {
                const size_t a = s.find_first_not_of(" \t\r\n");
                if (a == std::string::npos) return std::string{};
                const size_t b = s.find_last_not_of(" \t\r\n");
                return s.substr(a, b - a + 1);
            };
            const std::string key = trim(line.substr(0, colon));
            const std::string val_s = trim(line.substr(colon + 1));
            if (val_s.empty()) continue;
            char* end = nullptr;
            const double val = std::strtod(val_s.c_str(), &end);
            if (end == val_s.c_str() || !std::isfinite(val)) continue;
            if (key == "image_width") cal_w = val;
            else if (key == "image_height") cal_h = val;
            else if (key == "fx") p_fx = val;
            else if (key == "fy") p_fy = val;
            else if (key == "cx") p_cx = val;
            else if (key == "cy") p_cy = val;
            else if (key == "k1") d[0] = val;
            else if (key == "k2") d[1] = val;
            else if (key == "p1") d[2] = val;
            else if (key == "p2") d[3] = val;
            else if (key == "k3") d[4] = val;
        }
        if (runtime_w <= 0 || runtime_h <= 0 || cal_w <= 0.0 || cal_h <= 0.0 ||
            p_fx <= 0.0 || p_fy <= 0.0) {
            return false;
        }
        const double sx = static_cast<double>(runtime_w) / cal_w;
        const double sy = static_cast<double>(runtime_h) / cal_h;
        out.width = runtime_w;
        out.height = runtime_h;
        out.fx = p_fx * sx;
        out.fy = p_fy * sy;
        out.cx = p_cx * sx;
        out.cy = p_cy * sy;
        out.dist = d;
        return std::isfinite(out.fx) && std::isfinite(out.fy) &&
               std::isfinite(out.cx) && std::isfinite(out.cy);
    }

    bool raw_box_visible(double x, double y, double w, double h) const {
        return std::isfinite(x) && std::isfinite(y) && std::isfinite(w) && std::isfinite(h) &&
               w > 0.0 && h > 0.0 &&
               (x - w * 0.5) >= 0.0 && (y - h * 0.5) >= 0.0 &&
               (x + w * 0.5) <= static_cast<double>(width - 1) &&
               (y + h * 0.5) <= static_cast<double>(height - 1);
    }

    Point2d undistort_normalized(double x_d, double y_d) const {
        const double k1 = dist[0], k2 = dist[1], p1 = dist[2], p2 = dist[3], k3 = dist[4];
        double x = x_d;
        double y = y_d;
        if (k1 == 0.0 && k2 == 0.0 && p1 == 0.0 && p2 == 0.0 && k3 == 0.0) {
            return {x, y};
        }
        for (int iter = 0; iter < 15; ++iter) {
            const double r2 = x * x + y * y;
            const double r4 = r2 * r2;
            const double radial = 1.0 + k1 * r2 + k2 * r4 + k3 * r4 * r2;
            const double d_rad = k1 + 2.0 * k2 * r2 + 3.0 * k3 * r4;
            const double ex = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x) - x_d;
            const double ey = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y - y_d;
            if (std::max(std::abs(ex), std::abs(ey)) < 1e-12) break;
            const double j_xx = radial + 2.0 * x * x * d_rad + 2.0 * p1 * y + 6.0 * p2 * x;
            const double j_xy = 2.0 * x * y * d_rad + 2.0 * p1 * x + 2.0 * p2 * y;
            const double j_yy = radial + 2.0 * y * y * d_rad + 6.0 * p1 * y + 2.0 * p2 * x;
            const double det = j_xx * j_yy - j_xy * j_xy;
            if (std::abs(det) <= 1e-12) break;
            x -= (j_yy * ex - j_xy * ey) / det;
            y -= (-j_xy * ex + j_xx * ey) / det;
        }
        return {x, y};
    }

    Point2d distort_normalized(double x, double y) const {
        const double k1 = dist[0], k2 = dist[1], p1 = dist[2], p2 = dist[3], k3 = dist[4];
        const double r2 = x * x + y * y;
        const double r4 = r2 * r2;
        const double r6 = r4 * r2;
        const double radial = 1.0 + k1 * r2 + k2 * r4 + k3 * r6;
        return {
            x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x),
            y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y,
        };
    }

    Point2d undistort_pixel(double u, double v) const {
        const Point2d n = undistort_normalized((u - cx) / fx, (v - cy) / fy);
        return {n.x * fx + cx, n.y * fy + cy};
    }

    Point2d distort_pixel(double u, double v) const {
        const Point2d d = distort_normalized((u - cx) / fx, (v - cy) / fy);
        return {d.x * fx + cx, d.y * fy + cy};
    }

    // Undistort 32-point sampled box boundary and compute exact polygon area via shoelace formula.
    BoxMeasurement measure_box(double x, double y, double w, double h) const {
        BoxMeasurement out{};
        const Point2d center = undistort_pixel(x, y);
        if (!std::isfinite(center.x) || !std::isfinite(center.y)) return out;

        const std::array<Point2d, 4> corners{{
            {x - w * 0.5, y - h * 0.5},
            {x + w * 0.5, y - h * 0.5},
            {x + w * 0.5, y + h * 0.5},
            {x - w * 0.5, y + h * 0.5},
        }};
        std::array<Point2d, 32> rel{};
        int idx = 0;
        for (int e = 0; e < 4; ++e) {
            const Point2d& a = corners[e];
            const Point2d& b = corners[(e + 1) % 4];
            for (int k = 0; k < 8; ++k) {
                const double t = static_cast<double>(k) / 8.0;
                const Point2d p = undistort_pixel(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t);
                if (!std::isfinite(p.x) || !std::isfinite(p.y)) return out;
                rel[idx++] = {p.x - center.x, p.y - center.y};
            }
        }
        double cross_sum = 0.0;
        for (int i = 0; i < 32; ++i) {
            const Point2d& cur = rel[i];
            const Point2d& nxt = rel[(i + 1) % 32];
            cross_sum += cur.x * nxt.y - cur.y * nxt.x;
        }
        const double area = 0.5 * std::abs(cross_sum);
        if (!std::isfinite(area) || area <= 0.0) return out;
        out.ideal_center = center;
        out.undistorted_area = area;
        out.valid = true;
        return out;
    }
};

}  // namespace lt

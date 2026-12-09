#pragma once

#include <algorithm>
#include <cmath>

namespace lt {

struct PnConfig {
    double n_lat = 3.0;
    double n_vert = 3.0;
    double base_acceleration = 2.5;
    double sprint_acceleration = 5.0;
    double drag_coeff = 0.0179;
    double max_a_lon_rate = 20.0;
    double max_a_z_rate = 15.0;
    double max_a_lat = 12.0;
    double max_a_lon = 7.0;
    double min_a_z = -6.5;
    double max_a_z = 10.0;
};

struct PnOutput {
    double a_lat = 0.0;
    double smoothed_a_lon = 0.0;
    double a_z = 0.0;
    double raw_a_z = 0.0;
    double target_a_lon = 0.0;
    double drag_comp = 0.0;
    double t_go = 30.0;
    double dt_loop = 0.05;
};

// Exact port of lighttrack_control/algorithms/guidance_law.py:ProportionalNavigationLaw.
class ProportionalNavigationLaw {
public:
    explicit ProportionalNavigationLaw(const PnConfig& cfg = PnConfig{}) : cfg_(cfg) {
        reset();
    }

    void reset() {
        t_go_initialized_ = false;
        smoothed_t_go_ = 30.0;
        smoothed_a_lon_ = 0.0;
        smoothed_a_z_ = 0.0;
        has_last_loop_time_ = false;
        last_loop_time_ = 0.0;
    }

    PnOutput compute(double now,
                     double lambda_dot_yaw,
                     double lambda_dot_pitch,
                     double vc_estimate,
                     double smoothed_scale,
                     double scale_rate,
                     bool scale_valid = true) {
        const double dt_loop = has_last_loop_time_ ? std::max(0.001, now - last_loop_time_) : 0.05;

        if (!scale_valid) {
            t_go_initialized_ = false;
            smoothed_t_go_ = 30.0;
        } else if (scale_rate > 0.5 && smoothed_scale > 10.0) {
            double current_t_go = std::min(smoothed_scale / scale_rate, 99.0);
            if (!t_go_initialized_) {
                smoothed_t_go_ = current_t_go;
                t_go_initialized_ = true;
            } else {
                if (current_t_go > smoothed_t_go_ + 5.0) {
                    current_t_go = smoothed_t_go_ + 5.0;
                }
                constexpr double kAlpha = 0.3;
                smoothed_t_go_ = smoothed_t_go_ * (1.0 - kAlpha) + current_t_go * kAlpha;
            }
        } else {
            if (t_go_initialized_) {
                smoothed_t_go_ -= dt_loop;
            } else {
                smoothed_t_go_ = 30.0;
            }
            if (smoothed_t_go_ > 100.0) {
                smoothed_t_go_ = 99.0;
            }
        }

        const double t_go = std::clamp(smoothed_t_go_, 0.1, 99.0);
        const double a_lat = std::clamp(cfg_.n_lat * vc_estimate * lambda_dot_yaw, -cfg_.max_a_lat, cfg_.max_a_lat);
        const double raw_a_z = cfg_.n_vert * vc_estimate * lambda_dot_pitch;

        const double drag_comp = cfg_.drag_coeff * (vc_estimate * vc_estimate);
        const double target_a_lon = ((t_go < 2.0) ? cfg_.sprint_acceleration : cfg_.base_acceleration) + drag_comp;

        if (has_last_loop_time_) {
            const double max_delta_z = cfg_.max_a_z_rate * dt_loop;
            const double delta_z = raw_a_z - smoothed_a_z_;
            if (std::abs(delta_z) > max_delta_z) {
                smoothed_a_z_ += std::copysign(max_delta_z, delta_z);
            } else {
                smoothed_a_z_ = raw_a_z;
            }

            const double max_delta_lon = cfg_.max_a_lon_rate * dt_loop;
            const double delta_lon = target_a_lon - smoothed_a_lon_;
            if (std::abs(delta_lon) > max_delta_lon) {
                smoothed_a_lon_ += std::copysign(max_delta_lon, delta_lon);
            } else {
                smoothed_a_lon_ = target_a_lon;
            }
        } else {
            smoothed_a_z_ = raw_a_z;
            smoothed_a_lon_ = target_a_lon;
        }

        const double a_z = std::clamp(smoothed_a_z_, cfg_.min_a_z, cfg_.max_a_z);
        smoothed_a_z_ = a_z;
        smoothed_a_lon_ = std::clamp(smoothed_a_lon_, 0.5, cfg_.max_a_lon);
        last_loop_time_ = now;
        has_last_loop_time_ = true;

        return PnOutput{a_lat, smoothed_a_lon_, a_z, raw_a_z, target_a_lon, drag_comp, t_go, dt_loop};
    }

    double smoothed_a_lon() const { return smoothed_a_lon_; }
    double smoothed_a_z() const { return smoothed_a_z_; }
    double smoothed_t_go() const { return smoothed_t_go_; }

private:
    PnConfig cfg_;
    bool t_go_initialized_ = false;
    double smoothed_t_go_ = 30.0;
    double smoothed_a_lon_ = 0.0;
    double smoothed_a_z_ = 0.0;
    bool has_last_loop_time_ = false;
    double last_loop_time_ = 0.0;
};

}  // namespace lt

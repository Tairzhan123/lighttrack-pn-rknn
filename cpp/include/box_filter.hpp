#pragma once

#include <algorithm>
#include <cmath>

namespace lt {

struct FilterCorrection {
    double innovation = 0.0;
    double variance = 0.0;
    double gain = 0.0;
    double velocity_gain = 0.0;
    double nis = 0.0;
};

struct BoxEstimate {
    double x = 0.0;
    double y = 0.0;
    double width = 0.0;
    double height = 0.0;
};

class PositionFilter {
public:
    PositionFilter(double accel_std = 80.0,
                   double init_pos_var = 4.0,
                   double init_vel_var = 400.0,
                   double min_meas_var = 0.25)
        : accel_std_(accel_std),
          init_pos_var_(init_pos_var),
          init_vel_var_(init_vel_var),
          min_meas_var_(min_meas_var),
          p00_(init_pos_var),
          p11_(init_vel_var) {}

    void reset(double position) {
        last_correction_ = FilterCorrection{};
        position_ = position;
        velocity_ = 0.0;
        p00_ = init_pos_var_;
        p01_ = 0.0;
        p11_ = init_vel_var_;
    }

    void shift(double delta, double extra_variance = 0.0) {
        position_ += delta;
        p00_ += std::max(0.0, extra_variance);
    }

    double predict(double dt) const {
        return position_ + velocity_ * dt;
    }

    double correct(double measurement, double dt, double variance) {
        return correct_internal(measurement, dt, variance, false, 3.0);
    }

    double correct_robust(double measurement, double dt, double variance, double gate_sigma = 3.0) {
        return correct_internal(measurement, dt, variance, true, gate_sigma);
    }

    double position() const { return position_; }
    double velocity() const { return velocity_; }
    double p00() const { return p00_; }
    double p01() const { return p01_; }
    double p11() const { return p11_; }
    const FilterCorrection& last_correction() const { return last_correction_; }

private:
    double correct_internal(double measurement, double dt, double variance, bool robust, double gate_sigma) {
        dt = std::clamp(dt, 0.001, 0.5);
        variance = std::max(min_meas_var_, variance);

        const double d2 = dt * dt;
        const double q = accel_std_ * accel_std_;
        double a = p00_ + 2.0 * dt * p01_ + d2 * p11_ + 0.25 * q * d2 * d2;
        const double b = p01_ + dt * p11_ + 0.5 * q * d2 * dt;
        double c = p11_ + q * d2;

        const double predicted = predict(dt);
        const double innovation = measurement - predicted;
        const double denom = std::max(1e-12, a + variance);
        const double base_nis = (innovation * innovation) / denom;

        double eff_var = variance;
        if (robust) {
            const double gate2 = gate_sigma * gate_sigma;
            const double innov2 = innovation * innovation;
            if (innov2 > gate2 * denom) {
                eff_var = variance * std::sqrt(innov2 / denom) / std::max(1e-6, gate_sigma);
            }
        } else if (innovation * innovation > 9.0 * denom) {
            a += 0.25 * innovation * innovation;
            c += q;
        }

        const double s_eff = std::max(1e-12, a + eff_var);
        const double k0 = a / s_eff;
        const double k1 = b / s_eff;

        last_correction_ = FilterCorrection{innovation, eff_var, k0, k1, base_nis};
        position_ = predicted + k0 * innovation;
        velocity_ += k1 * innovation;

        // Joseph-form covariance update preserves symmetry and PSD guarantees.
        const double u = 1.0 - k0;
        p00_ = std::max(0.0, u * u * a + k0 * k0 * eff_var);
        p01_ = u * (b - k1 * a) + k0 * k1 * eff_var;
        p11_ = std::max(0.001, c - 2.0 * k1 * b + k1 * k1 * (a + eff_var));
        return position_;
    }

    double accel_std_;
    double init_pos_var_;
    double init_vel_var_;
    double min_meas_var_;
    double position_ = 0.0;
    double velocity_ = 0.0;
    double p00_ = 4.0;
    double p01_ = 0.0;
    double p11_ = 400.0;
    FilterCorrection last_correction_{};
};

class BoxFilter {
public:
    BoxFilter()
        : x_(80.0, 4.0, 400.0, 0.25),
          y_(80.0, 4.0, 400.0, 0.25),
          log_w_(0.5, 0.0004, 0.04, 0.0001),
          log_h_(0.5, 0.0004, 0.04, 0.0001) {}

    void reset(double cx, double cy, double w, double h) {
        x_.reset(cx);
        y_.reset(cy);
        log_w_.reset(std::log(std::max(1.0, w)));
        log_h_.reset(std::log(std::max(1.0, h)));
        initialized_ = true;
    }

    void apply_egomotion_shift(double dx, double dy) {
        if (!initialized_) return;
        const double sigma = 0.03 * std::hypot(dx, dy) + 1.5;
        const double var = sigma * sigma;
        x_.shift(dx, var);
        y_.shift(dy, var);
    }

    // Center-only extrapolation avoids positive-feedback scale runaway.
    BoxEstimate predict(double dt) const {
        return BoxEstimate{
            x_.predict(dt),
            y_.predict(dt),
            std::exp(log_w_.position()),
            std::exp(log_h_.position()),
        };
    }

    BoxEstimate correct(double cx, double cy, double w, double h,
                        double dt, double center_var, double log_size_var,
                        double scale_gate_sigma = 3.0) {
        return BoxEstimate{
            x_.correct(cx, dt, center_var),
            y_.correct(cy, dt, center_var),
            std::exp(log_w_.correct_robust(std::log(std::max(1.0, w)), dt, log_size_var, scale_gate_sigma)),
            std::exp(log_h_.correct_robust(std::log(std::max(1.0, h)), dt, log_size_var, scale_gate_sigma)),
        };
    }

    bool initialized() const { return initialized_; }
    const PositionFilter& x_filter() const { return x_; }
    const PositionFilter& y_filter() const { return y_; }
    const PositionFilter& log_w_filter() const { return log_w_; }
    const PositionFilter& log_h_filter() const { return log_h_; }

private:
    PositionFilter x_;
    PositionFilter y_;
    PositionFilter log_w_;
    PositionFilter log_h_;
    bool initialized_ = false;
};

}  // namespace lt

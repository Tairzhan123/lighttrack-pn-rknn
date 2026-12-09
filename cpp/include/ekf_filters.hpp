#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

namespace lt {

// Exact port of lighttrack_control/algorithms/filters.py:ContinuousEKF.
// 2-state [relative_angle, inertial_rate] EKF with capture-time delayed updates & re-propagation.
class ContinuousEKF {
public:
    explicit ContinuousEKF(double process_noise = 0.003,
                           double measurement_noise = 0.1,
                           size_t max_history = 150)
        : base_process_noise_(process_noise),
          measurement_noise_(measurement_noise),
          max_history_(max_history) {
        reset();
    }

    void reset() {
        x0_ = 0.0;
        x1_ = 0.0;
        p00_ = 1.0; p01_ = 0.0;
        p10_ = 0.0; p11_ = 1.0;
        history_.clear();
        last_measurement_time_ = -std::numeric_limits<double>::infinity();
    }

    void set_time(double timestamp) {
        if (history_.empty()) {
            history_.push_back(HistEntry{timestamp, 0.0, 0.0, x0_, x1_, p00_, p01_, p10_, p11_});
        }
    }

    bool covers(double timestamp) const {
        return !history_.empty() &&
               history_.front().t <= timestamp &&
               timestamp <= history_.back().t;
    }

    bool has_history() const { return !history_.empty(); }
    double oldest_time() const { return history_.empty() ? 0.0 : history_.front().t; }
    double newest_time() const { return history_.empty() ? 0.0 : history_.back().t; }

    void predict(double dt, double current_time, double omega = 0.0) {
        if (!std::isfinite(dt) || dt <= 0.0) return;
        if (!history_.empty() && current_time <= history_.back().t) return;
        set_time(current_time - dt);
        const double step_dt = current_time - history_.back().t;
        propagate(x0_, x1_, p00_, p01_, p10_, p11_, step_dt, omega);
        history_.push_back(HistEntry{current_time, step_dt, omega, x0_, x1_, p00_, p01_, p10_, p11_});
        if (history_.size() > max_history_) {
            history_.erase(history_.begin());
        }
    }

    std::optional<double> delayed_update(double z, double t_capture) {
        if (!covers(t_capture) || t_capture <= last_measurement_time_) {
            return std::nullopt;
        }
        auto it = std::lower_bound(
            history_.begin(), history_.end(), t_capture,
            [](const HistEntry& h, double t) { return h.t < t; });
        size_t idx = static_cast<size_t>(it - history_.begin());
        if (history_[idx].t != t_capture) {
            const HistEntry prev = history_[idx - 1];
            const double omega = history_[idx].omega;
            const double dt = t_capture - prev.t;
            double ix0 = prev.x0, ix1 = prev.x1;
            double ip00 = prev.p00, ip01 = prev.p01, ip10 = prev.p10, ip11 = prev.p11;
            propagate(ix0, ix1, ip00, ip01, ip10, ip11, dt, omega);
            history_[idx].dt = history_[idx].t - t_capture;
            history_.insert(history_.begin() + static_cast<ptrdiff_t>(idx),
                            HistEntry{t_capture, dt, omega, ix0, ix1, ip00, ip01, ip10, ip11});
        }

        double x0 = history_[idx].x0, x1 = history_[idx].x1;
        double p00 = history_[idx].p00, p01 = history_[idx].p01;
        double p10 = history_[idx].p10, p11 = history_[idx].p11;

        const double residual = z - x0;
        const double S = p00 + measurement_noise_;
        const double nis = (residual * residual) / S;
        const double k0 = p00 / S;
        const double k1 = p10 / S;
        x0 += k0 * residual;
        x1 += k1 * residual;
        const double np00 = p00 - k0 * p00;
        const double np01 = p01 - k0 * p01;
        const double np10 = p10 - k1 * p00;
        const double np11 = p11 - k1 * p01;
        p00 = np00; p01 = np01; p10 = np10; p11 = np11;

        history_[idx].x0 = x0; history_[idx].x1 = x1;
        history_[idx].p00 = p00; history_[idx].p01 = p01;
        history_[idx].p10 = p10; history_[idx].p11 = p11;

        for (size_t i = idx + 1; i < history_.size(); ++i) {
            auto& e = history_[i];
            propagate(x0, x1, p00, p01, p10, p11, e.dt, e.omega);
            e.x0 = x0; e.x1 = x1;
            e.p00 = p00; e.p01 = p01; e.p10 = p10; e.p11 = p11;
        }
        x0_ = x0; x1_ = x1;
        p00_ = p00; p01_ = p01; p10_ = p10; p11_ = p11;
        last_measurement_time_ = t_capture;
        if (history_.size() > max_history_) {
            history_.erase(history_.begin(), history_.end() - static_cast<ptrdiff_t>(max_history_));
        }
        return nis;
    }

    std::pair<double, double> get_state() const { return {x0_, x1_}; }

private:
    struct HistEntry {
        double t = 0.0;
        double dt = 0.0;
        double omega = 0.0;
        double x0 = 0.0, x1 = 0.0;
        double p00 = 1.0, p01 = 0.0, p10 = 0.0, p11 = 1.0;
    };

    void propagate(double& x0, double& x1,
                   double& p00, double& p01, double& p10, double& p11,
                   double dt, double omega) const {
        const double nx0 = x0 + dt * x1 - omega * dt;
        const double nx1 = x1;
        // F * P * F^T + Q with F = [[1, dt], [0, 1]]
        const double q00 = base_process_noise_ * (dt * dt * dt) / 3.0;
        const double q01 = base_process_noise_ * (dt * dt) / 2.0;
        const double q11 = base_process_noise_ * dt;

        const double np00 = p00 + dt * (p10 + p01) + dt * dt * p11 + q00;
        const double np01 = p01 + dt * p11 + q01;
        const double np10 = p10 + dt * p11 + q01;
        const double np11 = p11 + q11;
        x0 = nx0; x1 = nx1;
        p00 = np00; p01 = np01; p10 = np10; p11 = np11;
    }

    double base_process_noise_ = 0.003;
    double measurement_noise_ = 0.1;
    size_t max_history_ = 150;
    double x0_ = 0.0, x1_ = 0.0;
    double p00_ = 1.0, p01_ = 0.0, p10_ = 0.0, p11_ = 1.0;
    std::vector<HistEntry> history_;
    double last_measurement_time_ = -std::numeric_limits<double>::infinity();
};

// Exact port of lighttrack_control/algorithms/filters.py:PixelScaleEKF.
class PixelScaleEKF {
public:
    explicit PixelScaleEKF(double process_noise = 20.0) : base_process_noise_(process_noise) {
        reset();
    }

    void reset() {
        x0_ = 0.0;
        x1_ = 0.0;
        p00_ = 100.0; p01_ = 0.0;
        p10_ = 0.0;   p11_ = 100.0;
        initialized_ = false;
    }

    void init_value(double size_px) {
        reset();
        x0_ = size_px;
        initialized_ = true;
    }

    bool initialized() const { return initialized_; }

    void predict(double dt) {
        if (dt <= 0.0001) dt = 0.0001;
        x0_ = x0_ + dt * x1_;
        const double q00 = base_process_noise_ * (dt * dt * dt) / 3.0;
        const double q01 = base_process_noise_ * (dt * dt) / 2.0;
        const double q11 = base_process_noise_ * dt;
        const double np00 = p00_ + dt * (p10_ + p01_) + dt * dt * p11_ + q00;
        const double np01 = p01_ + dt * p11_ + q01;
        const double np10 = p10_ + dt * p11_ + q01;
        const double np11 = p11_ + q11;
        p00_ = np00; p01_ = np01; p10_ = np10; p11_ = np11;
    }

    void update(double size_px) {
        const double r_adaptive = std::max(5.0, size_px * 0.2);
        const double y = size_px - x0_;
        const double S = p00_ + r_adaptive;
        const double k0 = p00_ / S;
        const double k1 = p10_ / S;
        x0_ += k0 * y;
        x1_ += k1 * y;
        const double np00 = (1.0 - k0) * p00_;
        const double np01 = (1.0 - k0) * p01_;
        const double np10 = -k1 * p00_ + p10_;
        const double np11 = -k1 * p01_ + p11_;
        p00_ = np00; p01_ = np01; p10_ = np10; p11_ = np11;
        initialized_ = true;
    }

    std::pair<double, double> get_state() const {
        return {std::max(x0_, 1.0), x1_};
    }

private:
    double base_process_noise_ = 20.0;
    double x0_ = 0.0, x1_ = 0.0;
    double p00_ = 100.0, p01_ = 0.0, p10_ = 0.0, p11_ = 100.0;
    bool initialized_ = false;
};

}  // namespace lt

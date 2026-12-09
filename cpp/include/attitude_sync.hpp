#pragma once

#include <algorithm>
#include <cmath>
#include <deque>
#include <mutex>
#include <optional>

namespace lt {

struct AttitudeSample {
    double roll = 0.0;
    double pitch = 0.0;
    double yaw = 0.0;
    double rollspeed = 0.0;
    double pitchspeed = 0.0;
    double yawspeed = 0.0;

    bool is_finite() const {
        return std::isfinite(roll) && std::isfinite(pitch) && std::isfinite(yaw) &&
               std::isfinite(rollspeed) && std::isfinite(pitchspeed) && std::isfinite(yawspeed);
    }
};

// Thread-safe port of lighttrack_control/algorithms/synchronization.py:AttitudeSynchronizer.
class AttitudeSynchronizer {
public:
    explicit AttitudeSynchronizer(size_t max_history = 500) : max_history_(max_history) {}

    bool add_sample(double timestamp, const AttitudeSample& sample) {
        if (!std::isfinite(timestamp) || !sample.is_finite()) return false;
        std::lock_guard<std::mutex> lk(mu_);
        if (!history_.empty() && timestamp <= history_.back().first) return false;
        history_.emplace_back(timestamp, sample);
        while (history_.size() > max_history_) history_.pop_front();
        while (!history_.empty() && (timestamp - history_.front().first) > 1.0) {
            history_.pop_front();
        }
        return true;
    }

    void reset(bool synchronized = false) {
        std::lock_guard<std::mutex> lk(mu_);
        history_.clear();
        synchronized_ = synchronized;
        ++epoch_;
    }

    void set_time_uncertainty(double u) {
        std::lock_guard<std::mutex> lk(mu_);
        time_uncertainty_s_ = u;
    }

    bool is_synchronized() const {
        std::lock_guard<std::mutex> lk(mu_);
        return synchronized_;
    }

    int epoch() const {
        std::lock_guard<std::mutex> lk(mu_);
        return epoch_;
    }

    std::optional<AttitudeSample> get_at_time(double target_time, double max_diff = 0.1) const {
        std::lock_guard<std::mutex> lk(mu_);
        if (history_.empty()) return std::nullopt;
        auto it = std::lower_bound(
            history_.begin(), history_.end(), target_time,
            [](const Entry& e, double t) { return e.first < t; });

        const Entry* best = nullptr;
        if (it != history_.end()) best = &(*it);
        if (it != history_.begin()) {
            const Entry* prev = &(*(it - 1));
            if (!best || std::abs(prev->first - target_time) < std::abs(best->first - target_time)) {
                best = prev;
            }
        }
        if (!best || std::abs(best->first - target_time) > max_diff) return std::nullopt;
        return best->second;
    }

    std::optional<AttitudeSample> get_interpolated_at_time(double target_time, double max_diff = 0.2) const {
        std::lock_guard<std::mutex> lk(mu_);
        if (!synchronized_) return std::nullopt;
        if (history_.size() < 2) {
            if (!history_.empty() && std::abs(target_time - history_.front().first) < 1e-6) {
                return history_.front().second;
            }
            return std::nullopt;
        }
        if (target_time <= history_.front().first) {
            return (std::abs(target_time - history_.front().first) < 1e-6)
                       ? std::optional<AttitudeSample>(history_.front().second)
                       : std::nullopt;
        }
        if (target_time >= history_.back().first) {
            return (std::abs(target_time - history_.back().first) < 1e-6)
                       ? std::optional<AttitudeSample>(history_.back().second)
                       : std::nullopt;
        }

        auto it = std::upper_bound(
            history_.begin(), history_.end(), target_time,
            [](double t, const Entry& e) { return t < e.first; });
        const Entry& e2 = *it;
        const Entry& e1 = *(it - 1);
        const double span = e2.first - e1.first;
        if (span <= 0.0 || span > max_diff) return std::nullopt;

        const double w = (target_time - e1.first) / span;
        const AttitudeSample& a = e1.second;
        const AttitudeSample& b = e2.second;

        AttitudeSample out{};
        out.roll = a.roll + w * (b.roll - a.roll);
        out.pitch = a.pitch + w * (b.pitch - a.pitch);
        const double yaw_delta = std::atan2(std::sin(b.yaw - a.yaw), std::cos(b.yaw - a.yaw));
        const double yaw_unwrapped = a.yaw + w * yaw_delta;
        out.yaw = std::atan2(std::sin(yaw_unwrapped), std::cos(yaw_unwrapped));
        out.rollspeed = a.rollspeed + w * (b.rollspeed - a.rollspeed);
        out.pitchspeed = a.pitchspeed + w * (b.pitchspeed - a.pitchspeed);
        out.yawspeed = a.yawspeed + w * (b.yawspeed - a.yawspeed);
        return out;
    }

private:
    using Entry = std::pair<double, AttitudeSample>;
    size_t max_history_ = 500;
    mutable std::mutex mu_;
    std::deque<Entry> history_;
    bool synchronized_ = true;  // Live MAVLink reader explicitly resets to false until TIMESYNC locks.
    int epoch_ = 0;
    double time_uncertainty_s_ = 0.0;
};

}  // namespace lt

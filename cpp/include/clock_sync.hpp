#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <map>
#include <optional>
#include <string>

namespace lt {

// Exact port of lighttrack_control/algorithms/clock_sync.py.
// Maps FCU boot time (time_boot_ms) into host monotonic seconds using MAVLink TIMESYNC.
class ClockSync {
public:
    static constexpr double kMaxRtt = 0.050;
    static constexpr double kMaxAge = 5.0;
    static constexpr double kFutureTolerance = 0.002;
    static constexpr double kMaxSampleStep = 0.010;
    static constexpr size_t kMaxSamples = 32;

    struct Sample {
        double received = 0.0;
        double rtt = 0.0;
        double offset = 0.0;
    };

    ClockSync() { reset(); }

    void reset() {
        ++generation_;
        pending_.clear();
        samples_.clear();
        has_offset_ = false;
        offset_ = 0.0;
        has_uncertainty_ = false;
        uncertainty_ = 0.0;
        has_last_reply_ = false;
        last_reply_ = 0.0;
        has_last_boot_ms_ = false;
        last_boot_ms_ = 0;
        wraps_ = 0;
        has_last_mapped_ = false;
        last_mapped_ = 0.0;
        rejected_ = 0;
        last_rtt_ = 0.0;
        last_rejection_.clear();
    }

    void invalidate() {
        const bool had_boot = has_last_boot_ms_;
        const uint32_t boot = last_boot_ms_;
        const int64_t wraps = wraps_;
        reset();
        has_last_boot_ms_ = had_boot;
        last_boot_ms_ = boot;
        wraps_ = wraps;
    }

    int64_t request(double now) {
        for (auto it = pending_.begin(); it != pending_.end();) {
            if (now - it->second >= 1.0) it = pending_.erase(it);
            else ++it;
        }
        const int64_t token = static_cast<int64_t>(now * 1e9);
        pending_[token] = now;
        return token;
    }

    bool observe(int64_t token, int64_t remote_ns, double received) {
        auto it = pending_.find(token);
        if (it == pending_.end() || remote_ns <= 0) {
            if (it != pending_.end()) pending_.erase(it);
            ++rejected_;
            last_rejection_ = "unmatched_or_invalid_reply";
            return false;
        }
        const double sent = it->second;
        pending_.erase(it);
        const double rtt = received - sent;
        last_rtt_ = rtt;
        if (!(rtt >= 0.0 && rtt <= kMaxRtt)) {
            ++rejected_;
            last_rejection_ = "round_trip_time";
            return false;
        }
        const double sample_offset = (sent + received) * 0.5 - static_cast<double>(remote_ns) * 1e-9;
        if (has_offset_ && std::abs(sample_offset - offset_) > kMaxSampleStep) {
            ++rejected_;
            last_rejection_ = "offset_discontinuity";
            return false;
        }

        samples_.push_back(Sample{received, rtt, sample_offset});
        while (samples_.size() > kMaxSamples) samples_.pop_front();
        while (!samples_.empty() && (received - samples_.front().received) > kMaxAge) {
            samples_.pop_front();
        }
        if (samples_.empty()) return false;

        const Sample* best = &samples_.front();
        for (const auto& s : samples_) {
            if (s.rtt < best->rtt) best = &s;
        }

        if (has_offset_ && has_last_reply_ && samples_.size() > 3) {
            const double limit = 0.001 * std::max(0.0, received - last_reply_);
            offset_ += std::clamp(best->offset - offset_, -limit, limit);
        } else {
            offset_ = best->offset;
            has_offset_ = true;
        }

        uncertainty_ = best->rtt * 0.5 + 0.001 + std::abs(best->offset - offset_);
        has_uncertainty_ = true;
        last_reply_ = received;
        has_last_reply_ = true;
        last_rejection_.clear();
        return true;
    }

    bool locked(double now) const {
        if (!has_last_reply_) return false;
        const double age = now - last_reply_;
        if (!(age >= 0.0 && age <= kMaxAge)) return false;
        int recent = 0;
        for (const auto& s : samples_) {
            if (now - s.received <= kMaxAge) ++recent;
        }
        return recent >= 3;
    }

    std::optional<double> boot_seconds(uint32_t boot_ms, double received, bool has_received = true) {
        if (has_last_boot_ms_ && boot_ms < last_boot_ms_) {
            if (last_boot_ms_ > 0xFFFFFFFFu - 60000u && boot_ms < 60000u) {
                ++wraps_;
            } else if (last_boot_ms_ - boot_ms > 1000u) {
                reset();  // FCU reboot detected.
            } else {
                return std::nullopt;  // Duplicate/reordered packet.
            }
        }
        if (has_last_boot_ms_ && last_boot_ms_ == boot_ms) {
            return std::nullopt;
        }
        last_boot_ms_ = boot_ms;
        has_last_boot_ms_ = true;
        if (has_received && has_offset_) {
            const double remote_now = received - offset_;
            const double wrap_period_s = 4294967.296;  // 2^32 / 1000
            const int64_t est_wraps = static_cast<int64_t>(
                std::llround((remote_now - static_cast<double>(boot_ms) * 0.001) / wrap_period_s));
            if (est_wraps > wraps_) wraps_ = est_wraps;
        }
        return (static_cast<double>(boot_ms) + static_cast<double>(wraps_) * 4294967296.0) * 0.001;
    }

    std::optional<double> map_time(std::optional<double> boot_s, double received) {
        if (!boot_s.has_value() || !locked(received) || !has_offset_) {
            return std::nullopt;
        }
        const double mapped = *boot_s + offset_;
        if (!std::isfinite(mapped) || mapped > received + kFutureTolerance ||
            (has_last_mapped_ && mapped <= last_mapped_)) {
            ++rejected_;
            last_rejection_ = "future_or_reversed_telemetry";
            return std::nullopt;
        }
        last_mapped_ = mapped;
        has_last_mapped_ = true;
        return mapped;
    }

    int generation() const { return generation_; }
    bool has_offset() const { return has_offset_; }
    double offset() const { return offset_; }
    bool has_uncertainty() const { return has_uncertainty_; }
    double uncertainty() const { return uncertainty_; }
    bool has_last_reply() const { return has_last_reply_; }
    double last_reply() const { return last_reply_; }
    uint64_t rejected() const { return rejected_; }
    double last_rtt() const { return last_rtt_; }
    const std::string& last_rejection() const { return last_rejection_; }

private:
    int generation_ = 0;
    std::map<int64_t, double> pending_;
    std::deque<Sample> samples_;
    bool has_offset_ = false;
    double offset_ = 0.0;
    bool has_uncertainty_ = false;
    double uncertainty_ = 0.0;
    bool has_last_reply_ = false;
    double last_reply_ = 0.0;
    bool has_last_boot_ms_ = false;
    uint32_t last_boot_ms_ = 0;
    int64_t wraps_ = 0;
    bool has_last_mapped_ = false;
    double last_mapped_ = 0.0;
    uint64_t rejected_ = 0;
    double last_rtt_ = 0.0;
    std::string last_rejection_;
};

}  // namespace lt

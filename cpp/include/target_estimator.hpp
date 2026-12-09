#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <mutex>
#include <string>

#include "attitude_sync.hpp"
#include "camera_model.hpp"
#include "ekf_filters.hpp"

namespace lt {

struct EstimationOutput {
    bool valid = false;
    bool anomaly = false;
    std::string anomaly_reason;

    double vis_timestamp = 0.0;
    double lambda_dot_yaw = 0.0;
    double lambda_dot_pitch = 0.0;
    double vc_estimate = 4.0;
    double smoothed_scale = 1.0;
    double scale_rate = 0.0;
    bool scale_valid = false;
    double vis_cx = 0.0;
    double vis_cy = 0.0;
    double target_height = 0.0;
    double measured_pitch_rel = 0.0;
    double drone_yaw = 0.0;
    double drone_pitch = 0.0;
    double drone_roll = 0.0;
    double nis_residual = 0.0;
};

// Exact port of lighttrack_control/application/estimation.py (EventDrivenEstimator math).
// Thread-safe between MAVLink IMU thread (on_imu) and tracker main loop (on_vision).
class TargetEstimator {
public:
    static constexpr double kVisionTimeoutS = 0.5;
    static constexpr double kImuGapThresholdS = 0.1;
    static constexpr double kNisThreshold2D = 13.82;

    explicit TargetEstimator(const CameraModel& camera)
        : camera_(camera),
          kf_yaw_(0.05, 0.0005, 150),
          kf_pitch_(0.05, 0.0005, 150),
          pixel_ekf_(20.0) {}

    void set_camera(const CameraModel& camera) {
        std::lock_guard<std::mutex> lk(mu_);
        camera_ = camera;
    }

    const CameraModel& camera() const { return camera_; }

    void start_tracking(double now) {
        std::lock_guard<std::mutex> lk(mu_);
        tracking_active_ = true;
        tracking_started_at_ = now;
        reset_locked(now);
    }

    void stop_tracking(double now) {
        std::lock_guard<std::mutex> lk(mu_);
        tracking_active_ = false;
        reset_locked(now);
    }

    void reset_estimation(double now) {
        std::lock_guard<std::mutex> lk(mu_);
        reset_locked(now);
    }

    // Called from MAVLink thread on every trusted ATTITUDE message.
    // Returns true if an IMU gap anomaly (>0.1 s) occurred.
    bool on_imu(double timestamp, const AttitudeSample& att, bool clock_synchronized, int clock_epoch, int sync_epoch) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!tracking_active_) {
            has_last_imu_time_ = false;
            return false;
        }
        if (!clock_synchronized || clock_epoch != sync_epoch) return false;
        if (!std::isfinite(timestamp) ||
            timestamp < std::max(tracking_started_at_, estimation_started_at_) ||
            (has_last_imu_time_ && timestamp <= last_imu_time_)) {
            return false;
        }

        bool gap = false;
        if (has_last_imu_time_) {
            const double dt = timestamp - last_imu_time_;
            if (dt > kImuGapThresholdS) {
                gap = true;
                reset_locked(timestamp);
                kf_yaw_.set_time(timestamp);
                kf_pitch_.set_time(timestamp);
            } else {
                kf_yaw_.predict(dt, timestamp, att.yawspeed);
                kf_pitch_.predict(dt, timestamp, att.pitchspeed);
            }
        } else {
            kf_yaw_.set_time(timestamp);
            kf_pitch_.set_time(timestamp);
        }
        last_imu_time_ = timestamp;
        has_last_imu_time_ = true;
        return gap;
    }

    // Called from main tracker thread on each valid TRACKING frame.
    EstimationOutput on_vision(double vis_timestamp,
                               double now_monotonic,
                               double raw_cx, double raw_cy, double raw_w, double raw_h,
                               double cls_score,
                               const AttitudeSynchronizer& sync) {
        EstimationOutput out{};
        std::lock_guard<std::mutex> lk(mu_);

        if (!tracking_active_ || !std::isfinite(vis_timestamp) ||
            !std::isfinite(raw_cx) || !std::isfinite(raw_cy) ||
            !std::isfinite(raw_w) || !std::isfinite(raw_h) || !std::isfinite(cls_score)) {
            return out;
        }
        if (cls_score < 0.7 || raw_w < 4.0 || raw_h < 4.0 || raw_w > 800.0 || raw_h > 600.0) {
            return out;
        }
        if (vis_timestamp < std::max(tracking_started_at_, estimation_started_at_)) return out;
        const double age = now_monotonic - vis_timestamp;
        if (!(age >= 0.0 && age <= kVisionTimeoutS)) return out;
        if (has_last_vision_time_ && vis_timestamp <= last_vision_time_) return out;

        if (!kf_yaw_.covers(vis_timestamp) || !kf_pitch_.covers(vis_timestamp)) {
            out.anomaly = true;
            out.anomaly_reason = "imu_history_unavailable";
            return out;
        }

        const bool center_visible =
            (raw_cx >= 0.0 && raw_cx <= static_cast<double>(camera_.width - 1) &&
             raw_cy >= 0.0 && raw_cy <= static_cast<double>(camera_.height - 1));
        if (!center_visible) {
            pixel_ekf_.reset();
            last_vision_time_ = vis_timestamp;
            has_last_vision_time_ = true;
            return out;
        }

        const auto interp = sync.get_interpolated_at_time(vis_timestamp);
        if (!interp.has_value()) return out;

        const bool scale_valid = camera_.raw_box_visible(raw_cx, raw_cy, raw_w, raw_h);
        Point2d ideal_center{};
        double undistorted_area = 0.0;
        if (scale_valid) {
            const BoxMeasurement bm = camera_.measure_box(raw_cx, raw_cy, raw_w, raw_h);
            if (!bm.valid) {
                pixel_ekf_.reset();
                last_vision_time_ = vis_timestamp;
                has_last_vision_time_ = true;
                return out;
            }
            ideal_center = bm.ideal_center;
            undistorted_area = bm.undistorted_area;
        } else {
            ideal_center = camera_.undistort_pixel(raw_cx, raw_cy);
            if (!std::isfinite(ideal_center.x) || !std::isfinite(ideal_center.y)) {
                pixel_ekf_.reset();
                last_vision_time_ = vis_timestamp;
                has_last_vision_time_ = true;
                return out;
            }
        }

        const auto [lambda_yaw_rel, lambda_pitch_rel] = roll_leveled_angles(
            ideal_center.x, ideal_center.y,
            camera_.fx, camera_.fy, camera_.cx, camera_.cy, interp->roll);

        const auto nis_yaw = kf_yaw_.delayed_update(lambda_yaw_rel, vis_timestamp);
        const auto nis_pitch = kf_pitch_.delayed_update(lambda_pitch_rel, vis_timestamp);
        if (nis_yaw.has_value() && nis_pitch.has_value()) {
            const double nis_res = *nis_yaw + *nis_pitch;
            out.nis_residual = nis_res;
            if (nis_res > kNisThreshold2D) {
                out.anomaly = true;
                out.anomaly_reason = "high_ekf_nis";
                return out;
            }
        }

        const double lambda_dot_yaw = kf_yaw_.get_state().second;
        const double lambda_dot_pitch = kf_pitch_.get_state().second;

        const double dt_vision = has_last_vision_time_
                                     ? std::max(0.001, vis_timestamp - last_vision_time_)
                                     : 0.033;
        last_vision_time_ = vis_timestamp;
        has_last_vision_time_ = true;

        double smoothed_scale = 1.0;
        double scale_rate = 0.0;
        double vc = 5.0;
        if (!scale_valid) {
            pixel_ekf_.reset();
            scale_rate = 0.0;
            vc = std::clamp(vc_smoothed_ > 0.1 ? vc_smoothed_ : 5.0, 4.0, 12.0);
        } else {
            const double eff_size = std::sqrt(undistorted_area);
            if (!pixel_ekf_.initialized()) {
                pixel_ekf_.init_value(eff_size);
                smoothed_scale = eff_size;
                scale_rate = 0.0;
                vc = 5.0;
            } else {
                pixel_ekf_.predict(dt_vision);
                pixel_ekf_.update(eff_size);
                const auto st = pixel_ekf_.get_state();
                smoothed_scale = st.first;
                scale_rate = st.second;
                const double norm_growth = scale_rate / std::max(1.0, smoothed_scale);
                const double raw_vc = std::clamp(5.0 + std::max(0.0, norm_growth * 60.0), 3.0, 16.0);
                vc = (vc_smoothed_ < 0.1) ? raw_vc : (0.8 * vc_smoothed_ + 0.2 * raw_vc);
                if (!std::isfinite(vc) || vc < 0.1) vc = 5.0;
            }
        }
        vc_smoothed_ = vc;

        out.valid = true;
        out.vis_timestamp = vis_timestamp;
        out.lambda_dot_yaw = std::isfinite(lambda_dot_yaw) ? lambda_dot_yaw : 0.0;
        out.lambda_dot_pitch = std::isfinite(lambda_dot_pitch) ? lambda_dot_pitch : 0.0;
        out.vc_estimate = vc;
        out.smoothed_scale = smoothed_scale;
        out.scale_rate = scale_rate;
        out.scale_valid = scale_valid;
        out.vis_cx = ideal_center.x;
        out.vis_cy = ideal_center.y;
        out.target_height = raw_h;
        out.measured_pitch_rel = lambda_pitch_rel;
        out.drone_yaw = interp->yaw;
        out.drone_pitch = interp->pitch;
        out.drone_roll = interp->roll;
        return out;
    }

private:
    void reset_locked(double timestamp) {
        estimation_started_at_ = std::max(timestamp, estimation_started_at_);
        kf_yaw_.reset();
        kf_pitch_.reset();
        pixel_ekf_.reset();
        has_last_imu_time_ = false;
        has_last_vision_time_ = false;
        vc_smoothed_ = 0.0;
    }

    CameraModel camera_;
    ContinuousEKF kf_yaw_;
    ContinuousEKF kf_pitch_;
    PixelScaleEKF pixel_ekf_;
    mutable std::mutex mu_;

    bool tracking_active_ = false;
    double tracking_started_at_ = -std::numeric_limits<double>::infinity();
    double estimation_started_at_ = -std::numeric_limits<double>::infinity();
    bool has_last_imu_time_ = false;
    double last_imu_time_ = 0.0;
    bool has_last_vision_time_ = false;
    double last_vision_time_ = 0.0;
    double vc_smoothed_ = 0.0;
};

}  // namespace lt

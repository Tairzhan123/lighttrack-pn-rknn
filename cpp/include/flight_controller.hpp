#pragma once

#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>

#include "attitude_sync.hpp"
#include "camera_model.hpp"
#include "lighttrack_rknn.hpp"
#include "mavlink_uart.hpp"
#include "pn_guidance.hpp"
#include "target_estimator.hpp"

namespace lt {

enum class FlightPhase {
    IDLE = 0,
    FLIGHT_ACQUIRE = 1,
    COORDINATE_PN = 2,
};

inline const char* flight_phase_to_string(FlightPhase p) {
    switch (p) {
        case FlightPhase::FLIGHT_ACQUIRE: return "FLIGHT";
        case FlightPhase::COORDINATE_PN: return "COORDINATE_PN";
        default: return "IDLE";
    }
}

struct VehicleControlConfig {
    double hover_throttle = 0.305;
    double thst_expo = 0.68;
    double tilt_limit_deg = 45.0;
    double max_roll_rate = 3.5;
    double max_pitch_rate = 3.0;
    double max_yaw_rate = 2.0;
    double min_thrust_coeff = 0.15;
    double max_thrust = 0.88;
    double roll_smooth_tau_s = 0.036;
    double pitch_smooth_tau_s = 0.093;
    double yaw_smooth_tau_s = 0.048;
    bool has_thrust_gain = true;
    double thrust_gain_da_z_du = 25.145;
    double camera_pitch_deg = 0.0;
    bool fov_pitch_guard_enabled = true;
    double fov_top_margin_px = 48.0;
};

// Load shared vehicle SysID JSON profile (e.g. configs/vehicle_quad_x_615_siyi_n7.json).
bool load_vehicle_profile_json(const std::string& path, PnConfig& pn, VehicleControlConfig& ctrl);

struct FlightControlConfig {
    bool enabled = false;
    bool dry_run = false;       // Run full Estimator + PN + Attitude math without physical MAVLink UART
    bool static_debug = false;  // Lock sent thrust to BASE_HOVER_THRUST & keep GUID_OPTIONS=8 (bench safety!)
    std::string mavlink_device;
    int mavlink_baud = 921600;
    std::string calibration_yaml;
    std::string vehicle_profile_json;
    double fallback_hfov_deg = 65.56;
    int stable_frame_threshold = 10;
    int max_unready_frames = 5;
    PnConfig pn{};
    VehicleControlConfig vehicle{};
};

struct FlightCommandSnapshot {
    FlightPhase phase = FlightPhase::IDLE;
    bool mavlink_connected = false;
    bool clock_locked = false;
    bool controller_ready = false;
    bool command_sent = false;
    int consecutive_stable = 0;

    double lambda_dot_yaw = 0.0;
    double lambda_dot_pitch = 0.0;
    double vc_estimate = 0.0;
    double t_go = 30.0;

    double a_lat = 0.0;
    double a_lon = 0.0;
    double a_z = 0.0;

    double roll_cmd_rad = 0.0;
    double pitch_cmd_rad = 0.0;
    double yaw_cmd_rad = 0.0;
    double thrust_cmd = 0.0;
    double hover_thrust = 0.305;
    std::array<float, 4> quat{1.0f, 0.0f, 0.0f, 0.0f};
};

inline double wrap_angle_rad(double a) {
    return std::atan2(std::sin(a), std::cos(a));
}

inline std::array<float, 4> euler_to_quaternion(double roll, double pitch, double yaw) {
    const double cr = std::cos(roll * 0.5);
    const double sr = std::sin(roll * 0.5);
    const double cp = std::cos(pitch * 0.5);
    const double sp = std::sin(pitch * 0.5);
    const double cy = std::cos(yaw * 0.5);
    const double sy = std::sin(yaw * 0.5);
    return {
        static_cast<float>(cr * cp * cy + sr * sp * sy),
        static_cast<float>(sr * cp * cy - cr * sp * sy),
        static_cast<float>(cr * sp * cy + sr * cp * sy),
        static_cast<float>(cr * cp * sy - sr * sp * cy),
    };
}

// Unified native C++17 port of:
// - application/state_manager.py (FLIGHT -> COORDINATE_PN gating)
// - application/estimation.py (TargetEstimator)
// - application/guidance.py (ProportionalNavigationLaw)
// - application/controller.py (DroneController: attitude/thrust smoothing, slew limits, pilot override, failsafe)
class FlightControlPipeline {
public:
    FlightControlPipeline(const FlightControlConfig& cfg, int frame_w, int frame_h);
    ~FlightControlPipeline();

    FlightControlPipeline(const FlightControlPipeline&) = delete;
    FlightControlPipeline& operator=(const FlightControlPipeline&) = delete;

    bool start();
    void stop();  // Safe shutdown: disengages, restores ALT_HOLD + GUID_OPTIONS=0.

    void on_tracking_start(double now_s);
    void on_tracking_stop(double now_s, bool preserve_flight_mode = false);

    // Feed latest LightTrack result from the main loop (sub-0.1 ms math!).
    FlightCommandSnapshot on_track_result(const TrackResult& tr, double frame_ts_s, double now_s);

    // Periodic watchdog (~20 Hz or per-frame): level flight hold during FLIGHT_ACQUIRE + VISION_TIMEOUT failsafe.
    void tick_watchdog(double now_s);

    FlightCommandSnapshot snapshot() const;
    const CameraModel& camera_model() const { return camera_; }
    MavlinkUart& mavlink() { return mavlink_; }
    AttitudeSynchronizer& synchronizer() { return sync_; }
    TargetEstimator& estimator() { return estimator_; }

    // Pure math step exposed for deterministic unit tests (exact match to controller.py).
    void compute_attitude_command(double now_s,
                                  double vis_cx, double vis_cy,
                                  double drone_roll, double drone_yaw,
                                  const PnOutput& pn,
                                  FlightCommandSnapshot& out_cmd,
                                  double drone_pitch = std::numeric_limits<double>::quiet_NaN(),
                                  double measured_pitch_rel = std::numeric_limits<double>::quiet_NaN(),
                                  double target_height = 0.0);

private:
    void on_imu_sample(double ts, const AttitudeSample& att, bool clock_sync, int clock_epoch);
    void on_mode_heartbeat(double ts, uint32_t mode_id);
    void on_timesync_reset(double ts);
    void transition_to(FlightPhase next, double now_s);
    void start_engage_worker(uint64_t gen, double now_s);

    static constexpr double kOptionsConfirmTimeoutS = 3.0;
    static constexpr uint8_t kAttitudeTypeMask = 1u | 2u | 4u;  // ignore body rates, use q + thrust

    FlightControlConfig cfg_;
    CameraModel camera_;
    AttitudeSynchronizer sync_{500};
    MavlinkUart mavlink_;
    TargetEstimator estimator_;
    ProportionalNavigationLaw pn_;

    mutable std::mutex mu_;
    FlightPhase phase_ = FlightPhase::IDLE;
    bool tracking_requested_ = false;
    bool controller_ready_ = false;
    bool mode_owned_ = false;
    bool guided_mode_seen_ = false;
    bool shutting_down_ = false;
    uint64_t tracking_gen_ = 0;

    int consecutive_stable_ = 0;
    int unready_streak_ = 0;
    double tracking_started_at_ = -1e9;
    double state_changed_at_ = -1e9;
    double last_guidance_time_ = -1e9;
    double last_guidance_vis_ts_ = -1e9;
    bool has_options_wait_since_ = false;
    double options_wait_since_ = 0.0;

    double base_hover_thrust_ = 0.305;
    double current_roll_rad_ = 0.0;
    double current_pitch_rad_ = 0.0;
    double current_yaw_rad_ = 0.0;
    bool has_commanded_yaw_ = false;
    double commanded_yaw_rad_ = 0.0;
    bool has_level_yaw_ = false;
    double level_yaw_rad_ = 0.0;
    bool has_last_loop_time_ = false;
    double last_loop_time_ = 0.0;
    double last_level_send_time_ = -1e9;
    uint64_t cmd_log_counter_ = 0;

    FlightCommandSnapshot last_snap_{};
    std::thread engage_thread_;
};

}  // namespace lt

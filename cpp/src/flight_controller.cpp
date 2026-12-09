#include "flight_controller.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>

namespace lt {

namespace {
double monotonic_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

std::string extract_json_object_section(const std::string& text, const std::string& section_name) {
    const std::string needle = "\"" + section_name + "\"";
    const size_t pos = text.find(needle);
    if (pos == std::string::npos) return {};
    const size_t open = text.find('{', pos + needle.size());
    if (open == std::string::npos) return {};
    int depth = 0;
    for (size_t i = open; i < text.size(); ++i) {
        if (text[i] == '{') ++depth;
        else if (text[i] == '}') {
            --depth;
            if (depth == 0) return text.substr(open, i - open + 1);
        }
    }
    return {};
}

bool extract_json_number(const std::string& scope, const std::string& key, double& out_val) {
    const std::string needle = "\"" + key + "\"";
    size_t pos = scope.find(needle);
    while (pos != std::string::npos) {
        size_t colon = scope.find(':', pos + needle.size());
        if (colon == std::string::npos) return false;
        size_t p = colon + 1;
        while (p < scope.size() && std::isspace(static_cast<unsigned char>(scope[p]))) ++p;
        if (p < scope.size() && (std::isdigit(static_cast<unsigned char>(scope[p])) || scope[p] == '-' || scope[p] == '+')) {
            char* endptr = nullptr;
            const double val = std::strtod(scope.c_str() + p, &endptr);
            if (endptr != scope.c_str() + p && std::isfinite(val)) {
                out_val = val;
                return true;
            }
        }
        pos = scope.find(needle, pos + needle.size());
    }
    return false;
}
}  // namespace

bool load_vehicle_profile_json(const std::string& path, PnConfig& pn, VehicleControlConfig& ctrl) {
    std::ifstream ifs(path);
    if (!ifs) return false;
    std::ostringstream ss;
    ss << ifs.rdbuf();
    const std::string text = ss.str();
    if (text.empty()) return false;

    double v = 0.0;
    // Top-level fallbacks
    if (extract_json_number(text, "hover_throttle", v) && v > 0.05 && v < 0.85) ctrl.hover_throttle = v;
    if (extract_json_number(text, "thst_expo", v) && v >= 0.0 && v <= 1.0) ctrl.thst_expo = v;

    const std::string pn_sec = extract_json_object_section(text, "pn_guidance");
    if (!pn_sec.empty()) {
        if (extract_json_number(pn_sec, "n_lat", v) && v > 0.0) pn.n_lat = v;
        if (extract_json_number(pn_sec, "n_vert", v) && v > 0.0) pn.n_vert = v;
        if (extract_json_number(pn_sec, "base_acceleration", v) && v > 0.0) pn.base_acceleration = v;
        if (extract_json_number(pn_sec, "sprint_acceleration", v) && v > 0.0) pn.sprint_acceleration = v;
        if (extract_json_number(pn_sec, "drag_coeff", v) && v >= 0.0) pn.drag_coeff = v;
        if (extract_json_number(pn_sec, "max_a_lon_rate", v) && v > 0.0) pn.max_a_lon_rate = v;
        if (extract_json_number(pn_sec, "max_a_z_rate", v) && v > 0.0) pn.max_a_z_rate = v;
        if (extract_json_number(pn_sec, "max_a_lat", v) && v > 0.0) pn.max_a_lat = v;
        if (extract_json_number(pn_sec, "max_a_lon", v) && v > 0.0) pn.max_a_lon = v;
        if (extract_json_number(pn_sec, "min_a_z", v)) pn.min_a_z = v;
        if (extract_json_number(pn_sec, "max_a_z", v) && v > pn.min_a_z) pn.max_a_z = v;
    }

    const std::string ctrl_sec = extract_json_object_section(text, "controller");
    if (!ctrl_sec.empty()) {
        if (extract_json_number(ctrl_sec, "hover_throttle", v) && v > 0.05 && v < 0.85) ctrl.hover_throttle = v;
        if (extract_json_number(ctrl_sec, "thst_expo", v) && v >= 0.0 && v <= 1.0) ctrl.thst_expo = v;
        if (extract_json_number(ctrl_sec, "tilt_limit_deg", v) && v >= 5.0 && v <= 65.0) ctrl.tilt_limit_deg = v;
        if (extract_json_number(ctrl_sec, "max_roll_rate", v) && v > 0.0) ctrl.max_roll_rate = v;
        if (extract_json_number(ctrl_sec, "max_pitch_rate", v) && v > 0.0) ctrl.max_pitch_rate = v;
        if (extract_json_number(ctrl_sec, "max_yaw_rate", v) && v > 0.0) ctrl.max_yaw_rate = v;
        if (extract_json_number(ctrl_sec, "min_thrust_coeff", v) && v > 0.0) ctrl.min_thrust_coeff = v;
        if (extract_json_number(ctrl_sec, "max_thrust", v) && v > ctrl.hover_throttle && v <= 1.0) ctrl.max_thrust = v;
        if (extract_json_number(ctrl_sec, "roll_smooth_tau_s", v) && v > 0.0) ctrl.roll_smooth_tau_s = v;
        if (extract_json_number(ctrl_sec, "pitch_smooth_tau_s", v) && v > 0.0) ctrl.pitch_smooth_tau_s = v;
        if (extract_json_number(ctrl_sec, "yaw_smooth_tau_s", v) && v > 0.0) ctrl.yaw_smooth_tau_s = v;
        if (extract_json_number(ctrl_sec, "thrust_gain_da_z_du", v) && v > 0.0) {
            ctrl.has_thrust_gain = true;
            ctrl.thrust_gain_da_z_du = v;
        }
        if (extract_json_number(ctrl_sec, "camera_pitch_deg", v) && v >= -45.0 && v <= 60.0) {
            ctrl.camera_pitch_deg = v;
        }
        if (extract_json_number(ctrl_sec, "fov_top_margin_px", v) && v >= 0.0) {
            ctrl.fov_top_margin_px = v;
        }
    }

    if (!ctrl.has_thrust_gain) {
        const std::string pend_sec = extract_json_object_section(text, "pending_identification");
        if (!pend_sec.empty() && extract_json_number(pend_sec, "thrust_gain_da_z_du", v) && v > 0.0) {
            ctrl.has_thrust_gain = true;
            ctrl.thrust_gain_da_z_du = v;
        }
    }
    return true;
}

FlightControlPipeline::FlightControlPipeline(const FlightControlConfig& cfg, int frame_w, int frame_h)
    : cfg_(cfg),
      camera_(CameraModel::from_fov(frame_w, frame_h, cfg.fallback_hfov_deg)),
      sync_(500),
      mavlink_(sync_),
      estimator_(camera_),
      pn_(cfg.pn),
      base_hover_thrust_(cfg.vehicle.hover_throttle) {
    if (!cfg_.vehicle_profile_json.empty()) {
        if (load_vehicle_profile_json(cfg_.vehicle_profile_json, cfg_.pn, cfg_.vehicle)) {
            pn_ = ProportionalNavigationLaw(cfg_.pn);
            base_hover_thrust_ = cfg_.vehicle.hover_throttle;
            std::fprintf(stderr,
                         "[FlightCtrl] Loaded vehicle profile %s (hover=%.4f tilt=%.1f deg N_lat=%.2f N_vert=%.2f drag=%.4f)\n",
                         cfg_.vehicle_profile_json.c_str(), base_hover_thrust_, cfg_.vehicle.tilt_limit_deg,
                         cfg_.pn.n_lat, cfg_.pn.n_vert, cfg_.pn.drag_coeff);
        } else {
            std::fprintf(stderr, "[FlightCtrl] Warning: failed to load vehicle profile %s; using defaults\n",
                         cfg_.vehicle_profile_json.c_str());
        }
    }
    if (!cfg_.calibration_yaml.empty()) {
        CameraModel loaded{};
        if (CameraModel::from_yaml(cfg_.calibration_yaml, frame_w, frame_h, loaded)) {
            camera_ = loaded;
            estimator_.set_camera(camera_);
            std::fprintf(stderr, "[FlightCtrl] Loaded camera calibration %s @ %dx%d (fx=%.1f fy=%.1f cx=%.1f cy=%.1f)\n",
                         cfg_.calibration_yaml.c_str(), frame_w, frame_h,
                         camera_.fx, camera_.fy, camera_.cx, camera_.cy);
        } else {
            std::fprintf(stderr, "[FlightCtrl] Warning: failed to load %s; using fallback FOV %.2f deg\n",
                         cfg_.calibration_yaml.c_str(), cfg_.fallback_hfov_deg);
        }
    } else {
        std::fprintf(stderr, "[FlightCtrl] Camera intrinsics @ %dx%d (FOV=%.2f deg): fx=%.1f fy=%.1f cx=%.1f cy=%.1f\n",
                     frame_w, frame_h, cfg_.fallback_hfov_deg,
                     camera_.fx, camera_.fy, camera_.cx, camera_.cy);
    }

    mavlink_.set_imu_callback([this](double ts, const AttitudeSample& att, bool clock_sync, int epoch) {
        on_imu_sample(ts, att, clock_sync, epoch);
    });
    mavlink_.set_mode_callback([this](double ts, uint32_t mode_id) {
        on_mode_heartbeat(ts, mode_id);
    });
    mavlink_.set_timesync_reset_callback([this](double ts) {
        on_timesync_reset(ts);
    });
}

FlightControlPipeline::~FlightControlPipeline() {
    stop();
}

bool FlightControlPipeline::start() {
    if (!cfg_.enabled) return true;
    if (cfg_.dry_run) {
        sync_.reset(true);
        std::fprintf(stderr, "[FlightCtrl] Started in DRY-RUN PN mode (no UART commands sent, static_debug=%d)\n",
                     cfg_.static_debug ? 1 : 0);
        return true;
    }
    if (cfg_.mavlink_device.empty()) {
        std::fprintf(stderr, "[FlightCtrl] Error: --mavlink device required when flight control is enabled\n");
        return false;
    }
    if (!mavlink_.start(cfg_.mavlink_device, cfg_.mavlink_baud)) {
        return false;
    }
    std::fprintf(stderr, "[FlightCtrl] Live MAVLink PN armed on %s @ %d baud (static_debug=%d, stable_frames=%d)\n",
                 cfg_.mavlink_device.c_str(), cfg_.mavlink_baud,
                 cfg_.static_debug ? 1 : 0, cfg_.stable_frame_threshold);
    return true;
}

void FlightControlPipeline::stop() {
    bool was_active = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        shutting_down_ = true;
        was_active = mode_owned_ || tracking_requested_ || controller_ready_;
        controller_ready_ = false;
        tracking_requested_ = false;
        ++tracking_gen_;
    }
    if (engage_thread_.joinable()) engage_thread_.join();
    if (was_active && cfg_.enabled && !cfg_.dry_run && mavlink_.is_running()) {
        std::fprintf(stderr, "[FlightCtrl] Safe shutdown: restoring ALT_HOLD + GUID_OPTIONS=0\n");
        mavlink_.set_mode_confirmed(mav::kCopterModeAltHold, 2, 0.5);
        mavlink_.set_guid_options_confirmed(0, 2, 0.5);
    }
    mavlink_.stop();
}

void FlightControlPipeline::on_imu_sample(double ts, const AttitudeSample& att, bool clock_sync, int clock_epoch) {
    const bool gap = estimator_.on_imu(ts, att, clock_sync, clock_epoch, sync_.epoch());
    if (gap) {
        std::lock_guard<std::mutex> lk(mu_);
        if (tracking_requested_) {
            std::fprintf(stderr, "[FlightCtrl] IMU gap >0.1s; resetting stability streak & dropping to FLIGHT\n");
            consecutive_stable_ = 0;
            if (phase_ == FlightPhase::COORDINATE_PN) {
                transition_to(FlightPhase::FLIGHT_ACQUIRE, ts);
            }
        }
    }
}

void FlightControlPipeline::on_timesync_reset(double ts) {
    estimator_.reset_estimation(ts);
    std::lock_guard<std::mutex> lk(mu_);
    consecutive_stable_ = 0;
    if (phase_ == FlightPhase::COORDINATE_PN) {
        transition_to(FlightPhase::FLIGHT_ACQUIRE, ts);
    }
}

void FlightControlPipeline::on_mode_heartbeat(double ts, uint32_t mode_id) {
    bool pilot_override = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!tracking_requested_ || ts < tracking_started_at_) return;
        if (mode_id == mav::kCopterModeGuidedNoGps) {
            guided_mode_seen_ = true;
            return;
        }
        if (!guided_mode_seen_) return;
        // Pilot switched out of GUIDED_NOGPS -> immediately yield control without touching flight mode!
        pilot_override = true;
        ++tracking_gen_;
        tracking_requested_ = false;
        controller_ready_ = false;
        mode_owned_ = false;
        guided_mode_seen_ = false;
        phase_ = FlightPhase::IDLE;
        consecutive_stable_ = 0;
        last_snap_.phase = FlightPhase::IDLE;
        last_snap_.controller_ready = false;
    }
    if (pilot_override) {
        std::fprintf(stderr, "[FlightCtrl] PILOT OVERRIDE: flight mode changed to %u; stopping PN control\n", mode_id);
        estimator_.stop_tracking(ts);
        pn_.reset();
    }
}

void FlightControlPipeline::transition_to(FlightPhase next, double now_s) {
    if (phase_ == next) return;
    std::fprintf(stderr, "[FlightCtrl] PHASE: %s -> %s\n",
                 flight_phase_to_string(phase_), flight_phase_to_string(next));
    phase_ = next;
    state_changed_at_ = now_s;
    pn_.reset();
    has_level_yaw_ = false;
    has_commanded_yaw_ = false;
    last_guidance_vis_ts_ = -1e9;
    last_guidance_time_ = now_s;
    last_loop_time_ = now_s;
    has_last_loop_time_ = true;
    cmd_log_counter_ = 0;

    if (next == FlightPhase::FLIGHT_ACQUIRE) {
        consecutive_stable_ = 0;
        unready_streak_ = 0;
        current_roll_rad_ = 0.0;
        current_pitch_rad_ = 0.0;
    } else if (next == FlightPhase::COORDINATE_PN) {
        unready_streak_ = 0;
    }

    if (cfg_.enabled && !cfg_.dry_run && mavlink_.is_running()) {
        const int32_t want_opt = (next == FlightPhase::COORDINATE_PN ||
                                  (next == FlightPhase::FLIGHT_ACQUIRE && cfg_.static_debug))
                                     ? 8
                                     : 0;
        mavlink_.set_guid_options_async(want_opt);
        if (controller_ready_ && (next == FlightPhase::FLIGHT_ACQUIRE || next == FlightPhase::COORDINATE_PN)) {
            has_options_wait_since_ = true;
            options_wait_since_ = now_s;
        } else {
            has_options_wait_since_ = false;
        }
    }
}

void FlightControlPipeline::start_engage_worker(uint64_t gen, double now_s) {
    if (engage_thread_.joinable()) engage_thread_.join();
    engage_thread_ = std::thread([this, gen, now_s]() {
        double hover_thr = cfg_.vehicle.hover_throttle;
        if (!mavlink_.request_hover_throttle(hover_thr, 20, 0.5)) {
            std::fprintf(stderr, "[FlightCtrl] Failed to read MOT_THST_HOVER; control remains disabled\n");
            on_tracking_stop(monotonic_s(), false);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (gen != tracking_gen_ || shutting_down_) return;
            mode_owned_ = true;
        }
        if (!mavlink_.set_mode_confirmed(mav::kCopterModeGuidedNoGps, 3, 1.0)) {
            std::fprintf(stderr, "[FlightCtrl] Failed to confirm GUIDED_NOGPS (mode 20); control disabled\n");
            on_tracking_stop(monotonic_s(), false);
            return;
        }
        const double t_ready = monotonic_s();
        const auto latest = sync_.get_at_time(t_ready, 0.25);
        if (!latest.has_value()) {
            std::fprintf(stderr, "[FlightCtrl] No fresh attitude at tracking start; control disabled\n");
            on_tracking_stop(t_ready, false);
            return;
        }

        std::lock_guard<std::mutex> lk(mu_);
        if (gen != tracking_gen_ || shutting_down_) return;
        base_hover_thrust_ = hover_thr;
        guided_mode_seen_ = true;
        current_roll_rad_ = latest->roll;
        current_pitch_rad_ = latest->pitch;
        current_yaw_rad_ = latest->yaw;
        last_loop_time_ = t_ready;
        has_last_loop_time_ = true;
        last_guidance_time_ = t_ready;
        last_guidance_vis_ts_ = -1e9;
        controller_ready_ = true;
        const int32_t init_opt = cfg_.static_debug ? 8 : 0;
        mavlink_.set_guid_options_async(init_opt);
        has_options_wait_since_ = true;
        options_wait_since_ = t_ready;
        std::fprintf(stderr, "[FlightCtrl] ENGAGED (mode=20, MOT_THST_HOVER=%.3f, yaw=%.1f deg)\n",
                     base_hover_thrust_, current_yaw_rad_ * 57.2957795);
        (void)now_s;
    });
}

void FlightControlPipeline::on_tracking_start(double now_s) {
    if (!cfg_.enabled) return;
    uint64_t gen = 0;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (shutting_down_) return;
        ++tracking_gen_;
        gen = tracking_gen_;
        tracking_requested_ = true;
        tracking_started_at_ = now_s;
        consecutive_stable_ = 0;
        controller_ready_ = cfg_.dry_run;
        guided_mode_seen_ = cfg_.dry_run;
        current_roll_rad_ = 0.0;
        current_pitch_rad_ = 0.0;
        has_commanded_yaw_ = false;
        has_level_yaw_ = false;
        has_options_wait_since_ = false;
        last_guidance_vis_ts_ = -1e9;
        last_guidance_time_ = now_s;
        last_loop_time_ = now_s;
        has_last_loop_time_ = true;
        phase_ = FlightPhase::FLIGHT_ACQUIRE;
        state_changed_at_ = now_s;
        pn_.reset();
    }
    estimator_.start_tracking(now_s);
    if (!cfg_.dry_run) {
        start_engage_worker(gen, now_s);
    } else {
        // Seed dry-run AttitudeSynchronizer + EKF with level attitude.
        AttitudeSample level{};
        sync_.add_sample(now_s - 0.02, level);
        sync_.add_sample(now_s, level);
        estimator_.on_imu(now_s - 0.02, level, true, sync_.epoch(), sync_.epoch());
        estimator_.on_imu(now_s, level, true, sync_.epoch(), sync_.epoch());
    }
}

void FlightControlPipeline::on_tracking_stop(double now_s, bool preserve_flight_mode) {
    if (!cfg_.enabled) return;
    bool restore_alt_hold = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        ++tracking_gen_;
        tracking_requested_ = false;
        controller_ready_ = false;
        guided_mode_seen_ = false;
        consecutive_stable_ = 0;
        phase_ = FlightPhase::IDLE;
        current_roll_rad_ = 0.0;
        current_pitch_rad_ = 0.0;
        has_commanded_yaw_ = false;
        has_level_yaw_ = false;
        has_options_wait_since_ = false;
        restore_alt_hold = (!cfg_.dry_run && mode_owned_ && !preserve_flight_mode && mavlink_.is_running());
        mode_owned_ = false;
        last_snap_.phase = FlightPhase::IDLE;
        last_snap_.controller_ready = false;
        last_snap_.command_sent = false;
    }
    estimator_.stop_tracking(now_s);
    pn_.reset();
    if (restore_alt_hold) {
        mavlink_.set_mode_confirmed(mav::kCopterModeAltHold, 2, 0.5);
        mavlink_.set_guid_options_async(0);
    }
}

void FlightControlPipeline::compute_attitude_command(double now_s,
                                                     double vis_cx, double vis_cy,
                                                     double drone_roll, double drone_yaw,
                                                     const PnOutput& pn,
                                                     FlightCommandSnapshot& out_cmd,
                                                     double drone_pitch,
                                                     double measured_pitch_rel,
                                                     double target_height) {
    // Exact port of lighttrack_control/application/controller.py (SysID-calibrated QUAD_X_615).
    const auto [desired_yaw_rel, leveled_pitch_rel] = roll_leveled_angles(
        vis_cx, vis_cy, camera_.fx, camera_.fy, camera_.cx, camera_.cy, drone_roll);
    const double raw_yaw_target = drone_yaw + desired_yaw_rel;

    const double effective_g = std::max(3.0, 9.81 + pn.a_z);
    double target_roll_rad = std::atan2(pn.a_lat, effective_g);
    double target_pitch_rad = std::atan2(-pn.smoothed_a_lon, effective_g);

    // Dynamic FOV pitch guard for fixed cameras: never pitch nose-down so
    // steep that the target exits the top edge of the camera sensor.
    if (cfg_.vehicle.fov_pitch_guard_enabled && std::isfinite(drone_pitch)) {
        const double pitch_rel = std::isfinite(measured_pitch_rel) ? measured_pitch_rel : leveled_pitch_rel;
        if (std::isfinite(pitch_rel) && camera_.fy > 0.0) {
            constexpr double kDeg2Rad = 3.14159265358979323846 / 180.0;
            const double cam_pitch_rad = cfg_.vehicle.camera_pitch_deg * kDeg2Rad;
            const double box_half_ang = (std::isfinite(target_height) && target_height > 0.0)
                                            ? std::atan2(0.5 * std::min(target_height, 0.5 * camera_.cy), camera_.fy)
                                            : 0.0;
            const double max_cam_elev = std::max(
                5.0 * kDeg2Rad,
                std::atan2(std::max(10.0, camera_.cy - cfg_.vehicle.fov_top_margin_px), camera_.fy) - box_half_ang);
            const double lambda_pitch_abs = drone_pitch + cam_pitch_rad + pitch_rel;
            const double pitch_fov_min = std::min(5.0 * kDeg2Rad, lambda_pitch_abs - cam_pitch_rad - max_cam_elev);
            if (target_pitch_rad < pitch_fov_min) {
                target_pitch_rad = pitch_fov_min;
            }
        }
    }

    // Combined vector tilt clamping so total tilt never exceeds ATC_ANGLE_MAX
    const double tilt_limit_rad = cfg_.vehicle.tilt_limit_deg * (3.14159265358979323846 / 180.0);
    const double tilt_norm = std::hypot(target_roll_rad, target_pitch_rad);
    if (tilt_norm > tilt_limit_rad && tilt_norm > 1e-9) {
        const double scale = tilt_limit_rad / tilt_norm;
        target_roll_rad *= scale;
        target_pitch_rad *= scale;
    }

    const double actual_dt = has_last_loop_time_ ? std::max(0.001, now_s - last_loop_time_) : 0.033;
    // dt-invariant exponential smoothing (consistent across 20/30/60 Hz vision loops)
    const double alpha_roll = 1.0 - std::exp(-actual_dt / std::max(1e-4, cfg_.vehicle.roll_smooth_tau_s));
    const double alpha_pitch = 1.0 - std::exp(-actual_dt / std::max(1e-4, cfg_.vehicle.pitch_smooth_tau_s));
    const double alpha_yaw = 1.0 - std::exp(-actual_dt / std::max(1e-4, cfg_.vehicle.yaw_smooth_tau_s));

    target_roll_rad = current_roll_rad_ + alpha_roll * (target_roll_rad - current_roll_rad_);
    target_pitch_rad = current_pitch_rad_ + alpha_pitch * (target_pitch_rad - current_pitch_rad_);

    const double max_d_roll = cfg_.vehicle.max_roll_rate * actual_dt;
    const double max_d_pitch = cfg_.vehicle.max_pitch_rate * actual_dt;
    const double max_d_yaw = cfg_.vehicle.max_yaw_rate * actual_dt;

    if (std::abs(target_roll_rad - current_roll_rad_) > max_d_roll) {
        target_roll_rad = current_roll_rad_ + std::copysign(max_d_roll, target_roll_rad - current_roll_rad_);
    }
    if (std::abs(target_pitch_rad - current_pitch_rad_) > max_d_pitch) {
        target_pitch_rad = current_pitch_rad_ + std::copysign(max_d_pitch, target_pitch_rad - current_pitch_rad_);
    }

    const double prev_yaw = has_commanded_yaw_ ? commanded_yaw_rad_ : drone_yaw;
    const double yaw_err = wrap_angle_rad(raw_yaw_target - prev_yaw);
    double yaw_step = yaw_err * alpha_yaw;
    if (std::abs(yaw_step) > max_d_yaw) {
        yaw_step = std::copysign(max_d_yaw, yaw_step);
    }
    const double target_yaw_abs = wrap_angle_rad(prev_yaw + yaw_step);
    commanded_yaw_rad_ = target_yaw_abs;
    has_commanded_yaw_ = true;

    current_roll_rad_ = target_roll_rad;
    current_pitch_rad_ = target_pitch_rad;
    current_yaw_rad_ = drone_yaw;
    last_loop_time_ = now_s;
    has_last_loop_time_ = true;

    const double min_thrust = std::max(0.05, base_hover_thrust_ - cfg_.vehicle.min_thrust_coeff);
    const double vertical_thrust = (cfg_.vehicle.has_thrust_gain && cfg_.vehicle.thrust_gain_da_z_du > 0.0)
                                       ? (base_hover_thrust_ + (effective_g - 9.81) / cfg_.vehicle.thrust_gain_da_z_du)
                                       : ((effective_g / 9.81) * base_hover_thrust_);
    const double cos_prod = std::max(0.15, std::cos(target_roll_rad) * std::cos(target_pitch_rad));
    const double target_thrust = std::clamp(vertical_thrust / cos_prod, min_thrust, cfg_.vehicle.max_thrust);
    const double command_thrust = cfg_.static_debug ? base_hover_thrust_ : target_thrust;

    out_cmd.a_lat = pn.a_lat;
    out_cmd.a_lon = pn.smoothed_a_lon;
    out_cmd.a_z = pn.a_z;
    out_cmd.t_go = pn.t_go;
    out_cmd.roll_cmd_rad = current_roll_rad_;
    out_cmd.pitch_cmd_rad = current_pitch_rad_;
    out_cmd.yaw_cmd_rad = target_yaw_abs;
    out_cmd.thrust_cmd = command_thrust;
    out_cmd.hover_thrust = base_hover_thrust_;
    out_cmd.quat = euler_to_quaternion(current_roll_rad_, current_pitch_rad_, target_yaw_abs);
}

FlightCommandSnapshot FlightControlPipeline::on_track_result(const TrackResult& tr,
                                                             double frame_ts_s,
                                                             double now_s) {
    if (!cfg_.enabled) return FlightCommandSnapshot{};

    // In dry-run mode, advance synthetic level IMU right past frame_ts_s so delayed_update works identically.
    if (cfg_.dry_run) {
        AttitudeSample level{};
        const double imu_ts = std::max(now_s, frame_ts_s + 0.001);
        sync_.add_sample(imu_ts, level);
        estimator_.on_imu(imu_ts, level, true, sync_.epoch(), sync_.epoch());
    }

    const bool track_valid = (tr.status == TrackerStatus::TRACKING &&
                              tr.cls_score >= 0.7 &&
                              tr.w >= 4.0 && tr.h >= 4.0 && tr.w <= 800.0 && tr.h <= 600.0);

    // 1. StateManager stability gating with hysteresis (matches state_manager.py on_frame_tracked)
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!tracking_requested_) return last_snap_;
        if (!track_valid) {
            if (phase_ == FlightPhase::COORDINATE_PN) {
                ++unready_streak_;
                if (unready_streak_ >= std::max(1, cfg_.max_unready_frames)) {
                    consecutive_stable_ = 0;
                    unready_streak_ = 0;
                    transition_to(FlightPhase::FLIGHT_ACQUIRE, now_s);
                    estimator_.reset_estimation(now_s);
                }
            } else {
                consecutive_stable_ = std::max(0, consecutive_stable_ - 5);
            }
            last_snap_.phase = phase_;
            last_snap_.consecutive_stable = consecutive_stable_;
            last_snap_.command_sent = false;
            return last_snap_;
        }
        unready_streak_ = 0;
        ++consecutive_stable_;
        if (phase_ == FlightPhase::FLIGHT_ACQUIRE && consecutive_stable_ >= cfg_.stable_frame_threshold) {
            transition_to(FlightPhase::COORDINATE_PN, now_s);
        }
    }

    // 2. Estimator (undistort + roll-level + ContinuousEKF delayed_update + NIS gate + PixelScaleEKF)
    const EstimationOutput est = estimator_.on_vision(
        frame_ts_s, now_s, tr.cx, tr.cy, tr.w, tr.h, tr.cls_score, sync_);

    if (est.anomaly) {
        std::lock_guard<std::mutex> lk(mu_);
        std::fprintf(stderr, "[FlightCtrl] Estimator anomaly (%s, NIS=%.2f); dropping to FLIGHT\n",
                     est.anomaly_reason.c_str(), est.nis_residual);
        consecutive_stable_ = 0;
        if (phase_ == FlightPhase::COORDINATE_PN) {
            transition_to(FlightPhase::FLIGHT_ACQUIRE, now_s);
        }
        estimator_.reset_estimation(now_s);
        last_snap_.phase = phase_;
        last_snap_.command_sent = false;
        return last_snap_;
    }

    // 3. Guidance (PN) + DroneController
    std::array<float, 4> q_to_send{};
    float thr_to_send = 0.0f;
    bool should_send_mav = false;
    FlightCommandSnapshot snap{};

    {
        std::lock_guard<std::mutex> lk(mu_);
        const auto mav_t = mavlink_.telemetry();
        snap.phase = phase_;
        snap.mavlink_connected = cfg_.dry_run ? true : mav_t.connected;
        snap.clock_locked = cfg_.dry_run ? true : mav_t.clock_locked;
        snap.controller_ready = controller_ready_;
        snap.consecutive_stable = consecutive_stable_;
        snap.hover_thrust = base_hover_thrust_;

        if (est.valid) {
            snap.lambda_dot_yaw = est.lambda_dot_yaw;
            snap.lambda_dot_pitch = est.lambda_dot_pitch;
            snap.vc_estimate = est.vc_estimate;
        }

        if (est.valid && phase_ == FlightPhase::COORDINATE_PN &&
            est.vis_timestamp >= state_changed_at_ &&
            est.vis_timestamp > last_guidance_vis_ts_) {
            const PnOutput pn_out = pn_.compute(
                now_s,
                est.lambda_dot_yaw,
                est.lambda_dot_pitch,
                est.vc_estimate,
                est.smoothed_scale,
                est.scale_rate,
                est.scale_valid);

            last_guidance_vis_ts_ = est.vis_timestamp;
            last_guidance_time_ = est.vis_timestamp;

            if (controller_ready_ && !shutting_down_) {
                const bool opt_ok = cfg_.dry_run || mavlink_.guid_options_confirmed(8);
                if (!opt_ok) {
                    if (!has_options_wait_since_) {
                        has_options_wait_since_ = true;
                        options_wait_since_ = now_s;
                    }
                } else {
                    has_options_wait_since_ = false;
                    compute_attitude_command(now_s, est.vis_cx, est.vis_cy,
                                             est.drone_roll, est.drone_yaw, pn_out, snap,
                                             est.drone_pitch, est.measured_pitch_rel, est.target_height);
                    q_to_send = snap.quat;
                    thr_to_send = static_cast<float>(snap.thrust_cmd);
                    should_send_mav = !cfg_.dry_run;
                    snap.command_sent = true;

                    if (++cmd_log_counter_ % 10 == 0) {
                        const char* tag = cfg_.dry_run ? "DRY-RUN PN"
                                                       : (cfg_.static_debug ? "STATIC DEBUG" : "TRUE PN");
                        std::fprintf(stderr,
                                     "[%s] t_go=%.1fs Vc=%.1f | a_lat=%+.2f a_lon=%.1f a_z=%+.2f | "
                                     "R=%+.1f° P=%+.1f° Y=%+.1f° THR=%.3f\n",
                                     tag, snap.t_go, snap.vc_estimate,
                                     snap.a_lat, snap.a_lon, snap.a_z,
                                     snap.roll_cmd_rad * 57.2957795,
                                     snap.pitch_cmd_rad * 57.2957795,
                                     snap.yaw_cmd_rad * 57.2957795,
                                     snap.thrust_cmd);
                    }
                }
            }
        }
        last_snap_ = snap;
    }

    if (should_send_mav) {
        mavlink_.send_attitude_target(q_to_send, kAttitudeTypeMask, 0.0f, 0.0f, 0.0f, thr_to_send);
    }
    return snap;
}

void FlightControlPipeline::tick_watchdog(double now_s) {
    if (!cfg_.enabled || cfg_.dry_run) return;

    bool send_level = false;
    bool trigger_failsafe_stop = false;
    std::array<float, 4> q_level{};
    float thr_level = 0.5f;

    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!controller_ready_ || shutting_down_ || !tracking_requested_) return;

        const int32_t expected_opt = (phase_ == FlightPhase::COORDINATE_PN || cfg_.static_debug) ? 8 : 0;
        const bool opt_ok = mavlink_.guid_options_confirmed(expected_opt);
        if (opt_ok) has_options_wait_since_ = false;

        // 1. Check VISION_TIMEOUT (in COORDINATE_PN) & GUID_OPTIONS confirmation timeout
        const bool stale_vision = (phase_ == FlightPhase::COORDINATE_PN &&
                                   (now_s - last_guidance_time_) > TargetEstimator::kVisionTimeoutS);
        const bool unconfirmed_opt = (has_options_wait_since_ &&
                                      (now_s - options_wait_since_) > kOptionsConfirmTimeoutS);
        if (stale_vision || unconfirmed_opt) {
            std::fprintf(stderr, "[FlightCtrl] WATCHDOG FAILSAFE (stale_vision=%d unconfirmed_guid_opt=%d)\n",
                         stale_vision ? 1 : 0, unconfirmed_opt ? 1 : 0);
            trigger_failsafe_stop = true;
        } else if (phase_ == FlightPhase::FLIGHT_ACQUIRE && mode_owned_ && guided_mode_seen_ &&
                   (now_s - last_level_send_time_) >= 0.05) {
            // 2. Maintain level flight at ~20 Hz during acquisition (matches controller.py maintain_level_flight)
            const auto mav_t = mavlink_.telemetry();
            if (mav_t.has_mode_id && mav_t.current_mode_id == mav::kCopterModeGuidedNoGps) {
                if (!opt_ok) {
                    if (!has_options_wait_since_) {
                        has_options_wait_since_ = true;
                        options_wait_since_ = now_s;
                    }
                } else {
                    const auto latest = sync_.get_at_time(now_s, 0.2);
                    if (latest.has_value()) {
                        if (!has_level_yaw_) {
                            level_yaw_rad_ = latest->yaw;
                            has_level_yaw_ = true;
                        }
                        q_level = euler_to_quaternion(0.0, 0.0, level_yaw_rad_);
                        thr_level = static_cast<float>(cfg_.static_debug ? base_hover_thrust_ : 0.5);
                        current_roll_rad_ = 0.0;
                        current_pitch_rad_ = 0.0;
                        current_yaw_rad_ = level_yaw_rad_;
                        last_loop_time_ = now_s;
                        has_last_loop_time_ = true;
                        last_level_send_time_ = now_s;
                        send_level = true;
                    }
                }
            }
        }
    }

    if (trigger_failsafe_stop) {
        on_tracking_stop(now_s, false);
    } else if (send_level) {
        mavlink_.send_attitude_target(q_level, kAttitudeTypeMask, 0.0f, 0.0f, 0.0f, thr_level);
    }
}

FlightCommandSnapshot FlightControlPipeline::snapshot() const {
    std::lock_guard<std::mutex> lk(mu_);
    return last_snap_;
}

}  // namespace lt

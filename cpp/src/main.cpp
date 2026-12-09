#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "flight_controller.hpp"
#include "frame_source.hpp"
#include "lighttrack_rknn.hpp"
#include "mjpeg_server.hpp"
#include "rga_ops.hpp"

namespace {

std::atomic<bool> g_stop{false};

void handle_signal(int) {
    g_stop.store(true);
}

void write_sysfs(const char* path, const char* value) {
    std::ofstream f(path);
    if (f) f << value;
}

int read_npu_freq_mhz() {
    const char* paths[] = {
        "/sys/class/devfreq/27700000.npu/cur_freq",
        "/sys/class/devfreq/fdab0000.npu/cur_freq",
    };
    for (const char* p : paths) {
        std::ifstream f(p);
        long long hz = 0;
        if (f && (f >> hz) && hz > 0) return static_cast<int>(hz / 1000000LL);
    }
    return 0;
}

void enable_performance_clocks() {
    write_sysfs("/sys/devices/system/cpu/cpufreq/policy0/scaling_governor", "performance");
    write_sysfs("/sys/devices/system/cpu/cpufreq/policy4/scaling_governor", "performance");
    write_sysfs("/sys/devices/system/cpu/cpufreq/policy6/scaling_governor", "performance");
    write_sysfs("/sys/class/devfreq/27700000.npu/governor", "performance");
    write_sysfs("/sys/class/devfreq/fdab0000.npu/governor", "performance");
    std::fprintf(stderr, "[PERF] Set CPU & NPU governors to performance (NPU=%d MHz)\n", read_npu_freq_mhz());
}

void print_usage(const char* argv0) {
    std::fprintf(
        stderr,
        "Usage: %s [options]\n"
        "  --device /dev/video51     V4L2 camera device\n"
        "  --video /path/file.mp4    Video file decoded via Rockchip MPP\n"
        "  --synthetic               Animated synthetic test scene (default if no source)\n"
        "  --width 1280 --height 720 Frame dimensions\n"
        "  --pixel-format NV12|UYVY  V4L2 pixel format (default NV12, uses direct NV12 ROI crop)\n"
        "  --nv12                    Use direct NV12 ROI pipeline on --video / --synthetic too\n"
        "  --headless                Disable MJPEG HTTP server (zero preview overhead for flight)\n"
        "  --z-model path.rknn       LightTrack template RKNN model (optional for camera-only preview)\n"
        "  --x-model path.rknn       LightTrack search RKNN model\n"
        "  --z-core 0|1|2|3          NPU core mask for z model (default 2 = CORE_1)\n"
        "  --x-core 0|1|2|3          NPU core mask for x model (default 1 = CORE_0)\n"
        "  --host 0.0.0.0 --port 17833 --quality 78\n"
        "  --pace-fps N              Target playback FPS for video/synthetic preview (default 30 for --video)\n"
        "  --perf                    Lock CPU & NPU governors to performance\n"
        "  --benchmark N             Run N frames and print stage latency stats, then exit\n"
        "  --no-peak-gate            Disable RV1106 peak separation gate (A/B)\n"
        "  --no-template-memory      Disable immutable anchor + EMA template memory (A/B)\n"
        "  --no-log-filter           Disable log-size Joseph BoxFilter (A/B)\n"
        "  --no-spiral-recovery      Disable multiscale spiral recovery (A/B)\n"
        "  --mavlink /dev/ttyS*      Enable live ArduCopter MAVLink UART + PN guidance\n"
        "  --baud 921600             MAVLink UART baud rate (default 921600)\n"
        "  --camera-yaml file.yaml   PINHOLE camera calibration YAML (default FOV 65.56 deg)\n"
        "  --vehicle-json file.json  Shared SysID vehicle & PN profile JSON (QUAD_X_615_SIYI_N7)\n"
        "  --hfov 65.56              Fallback horizontal FOV in degrees\n"
        "  --pn-dry-run              Run Estimator + PN + Attitude math without UART (bench/preview)\n"
        "  --static-debug            Bench safety: lock thrust to MOT_THST_HOVER, GUID_OPTIONS=8\n"
        "  --stable-frames N         Consecutive tracked frames before PN engage (default 30)\n"
        "  --fixed-box N             Optional fixed visual reticle size in px (0 = adaptive outer corners)\n",
        argv0);
}

}  // namespace

int main(int argc, char** argv) {
    lt::FrameSourceConfig src_cfg{};
    lt::TrackerPolicy policy{};
    lt::FlightControlConfig fc_cfg{};
    std::string z_model, x_model;
    std::string host = "0.0.0.0";
    int port = 17833;
    int quality = 78;
    int z_core = 2;  // RKNN_NPU_CORE_1
    int x_core = 1;  // RKNN_NPU_CORE_0 (fastest single-core on RK3576 & RK3588)
    int benchmark_frames = 0;
    double pace_fps = -1.0;
    int fixed_box_px = 0;
    bool perf_mode = false;
    bool headless = false;
    bool source_set = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto next_arg = [&]() -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", arg.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (arg == "--help" || arg == "-h") { print_usage(argv[0]); return 0; }
        else if (arg == "--device") { src_cfg.kind = lt::SourceKind::V4L2; src_cfg.device_or_path = next_arg(); source_set = true; }
        else if (arg == "--video") { src_cfg.kind = lt::SourceKind::VIDEO_FILE; src_cfg.device_or_path = next_arg(); source_set = true; }
        else if (arg == "--synthetic") { src_cfg.kind = lt::SourceKind::SYNTHETIC; source_set = true; }
        else if (arg == "--width") { src_cfg.width = std::atoi(next_arg()); }
        else if (arg == "--height") { src_cfg.height = std::atoi(next_arg()); }
        else if (arg == "--pixel-format") { src_cfg.pixel_format = next_arg(); }
        else if (arg == "--z-model") { z_model = next_arg(); }
        else if (arg == "--x-model") { x_model = next_arg(); }
        else if (arg == "--z-core") { z_core = std::atoi(next_arg()); }
        else if (arg == "--x-core") { x_core = std::atoi(next_arg()); }
        else if (arg == "--host") { host = next_arg(); }
        else if (arg == "--port") { port = std::atoi(next_arg()); }
        else if (arg == "--quality") { quality = std::atoi(next_arg()); }
        else if (arg == "--benchmark") { benchmark_frames = std::atoi(next_arg()); }
        else if (arg == "--pace-fps") { pace_fps = std::atof(next_arg()); }
        else if (arg == "--perf") { perf_mode = true; }
        else if (arg == "--no-peak-gate") { policy.peak_separation_enabled = false; }
        else if (arg == "--no-template-memory") { policy.template_memory_enabled = false; }
        else if (arg == "--no-log-filter") { policy.log_box_filter_enabled = false; }
        else if (arg == "--no-spiral-recovery") { policy.spiral_recovery_enabled = false; }
        else if (arg == "--bgr-model") { policy.model_expects_rgb = false; }
        else if (arg == "--no-zero-copy") { policy.zero_copy_enabled = false; }
        else if (arg == "--nv12") { src_cfg.prefer_nv12 = true; }
        else if (arg == "--headless" || arg == "--no-preview") { headless = true; }
        else if (arg == "--mavlink") { fc_cfg.enabled = true; fc_cfg.mavlink_device = next_arg(); }
        else if (arg == "--baud") { fc_cfg.mavlink_baud = std::atoi(next_arg()); }
        else if (arg == "--camera-yaml") { fc_cfg.calibration_yaml = next_arg(); }
        else if (arg == "--vehicle-json") { fc_cfg.vehicle_profile_json = next_arg(); }
        else if (arg == "--hfov") { fc_cfg.fallback_hfov_deg = std::atof(next_arg()); }
        else if (arg == "--pn-dry-run") { fc_cfg.enabled = true; fc_cfg.dry_run = true; }
        else if (arg == "--static-debug") { fc_cfg.static_debug = true; }
        else if (arg == "--stable-frames") { fc_cfg.stable_frame_threshold = std::max(1, std::atoi(next_arg())); }
        else if (arg == "--fixed-box") { fixed_box_px = std::max(0, std::atoi(next_arg())); }
        else {
            std::fprintf(stderr, "Unknown option: %s\n", arg.c_str());
            print_usage(argv[0]);
            return 2;
        }
    }

    if (!source_set) src_cfg.kind = lt::SourceKind::SYNTHETIC;

    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

    if (perf_mode) enable_performance_clocks();

    lt::RgaOps rga;
    std::fprintf(stderr, "[INIT] RGA hardware available: %s\n", rga.rga_available() ? "YES" : "NO (CPU fallback)");

    lt::FrameSource source(src_cfg, rga);
    if (!source.open()) {
        std::fprintf(stderr, "[INIT] Failed to open frame source\n");
        return 1;
    }

    lt::LightTrackRknn tracker(rga, policy);
    if (!z_model.empty() && !x_model.empty()) {
        if (!tracker.load_models(z_model, x_model, z_core, x_core)) {
            std::fprintf(stderr, "[INIT] Failed to load RKNN models\n");
            return 1;
        }
    } else {
        std::fprintf(stderr, "[INIT] No RKNN models passed; running in live video/RGA preview mode\n");
    }

    const bool use_nv12 = source.supports_nv12();

    lt::FlightControlPipeline flight_ctrl(fc_cfg, source.width(), source.height());
    if (fc_cfg.enabled && !flight_ctrl.start()) {
        std::fprintf(stderr, "[INIT] Failed to start FlightControlPipeline\n");
        return 1;
    }

    auto now_mono_s = []() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    };

    if (benchmark_frames > 0) {
        std::vector<uint8_t> bgr;
        lt::Nv12Frame nv12{};
        double ts = 0.0;
        if (use_nv12) {
            if (!source.acquire_nv12(nv12)) return 1;
            ts = nv12.timestamp_s;
        } else {
            if (!source.read_bgr(bgr, &ts)) return 1;
        }
        if (tracker.is_loaded()) {
            const double init_cx = (src_cfg.kind == lt::SourceKind::SYNTHETIC)
                                       ? (source.width() * 0.5 + source.width() * 0.28)
                                       : (source.width() * 0.5);
            const double init_cy = source.height() * 0.5;
            const auto init_res = use_nv12
                                      ? tracker.init_nv12(nv12.data, nv12.width, nv12.height,
                                                          init_cx, init_cy, 96.0, 96.0, ts,
                                                          nv12.w_stride, nv12.h_stride)
                                      : tracker.init(bgr.data(), source.width(), source.height(),
                                                     init_cx, init_cy, 96.0, 96.0, ts);
            if (fc_cfg.enabled) flight_ctrl.on_tracking_start(ts);
            std::fprintf(stderr, "[BENCH] Init: total=%.2fms rknn=%.2fms (zero_copy=%d pipeline=%s pn=%d)\n",
                         init_res.total_ms, init_res.rknn_ms, tracker.is_zero_copy() ? 1 : 0,
                         use_nv12 ? "NV12-direct" : "BGR", fc_cfg.enabled ? 1 : 0);
        }
        if (use_nv12) source.release_nv12(nv12);

        double sum_total = 0.0, sum_rknn = 0.0, sum_crop = 0.0, sum_post = 0.0, sum_pn_us = 0.0;
        double sum_cls = 0.0, sum_sep = 0.0;
        int tracking_ok = 0;
        int pn_cmds = 0;
        lt::FlightCommandSnapshot last_fc{};
        std::vector<double> totals;
        std::vector<double> rknns;
        totals.reserve(benchmark_frames);
        rknns.reserve(benchmark_frames);
        const auto t0 = std::chrono::steady_clock::now();
        int done = 0;
        for (int i = 0; i < benchmark_frames && !g_stop.load(); ++i) {
            if (use_nv12) {
                if (!source.acquire_nv12(nv12)) break;
                ts = nv12.timestamp_s;
            } else {
                if (!source.read_bgr(bgr, &ts)) break;
            }
            if (tracker.is_loaded()) {
                const auto r = use_nv12
                                   ? tracker.track_nv12(nv12.data, nv12.width, nv12.height, ts,
                                                        nv12.w_stride, nv12.h_stride)
                                   : tracker.track(bgr.data(), source.width(), source.height(), ts);
                if (fc_cfg.enabled) {
                    const auto tp0 = std::chrono::steady_clock::now();
                    last_fc = flight_ctrl.on_track_result(r, ts, now_mono_s());
                    sum_pn_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tp0).count();
                    if (last_fc.command_sent) ++pn_cmds;
                }
                sum_total += r.total_ms;
                sum_rknn += r.rknn_ms;
                sum_crop += r.crop_ms;
                sum_post += r.post_ms;
                sum_cls += r.cls_score;
                sum_sep += r.peak_separation;
                if (r.status == lt::TrackerStatus::TRACKING) ++tracking_ok;
                totals.push_back(r.total_ms);
                rknns.push_back(r.rknn_ms);
            }
            if (use_nv12) source.release_nv12(nv12);
            ++done;
        }
        const double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[BENCH] %d frames in %.2fs (%.1f FPS) | NPU=%d MHz | zero_copy=%d | pipeline=%s\n",
                     done, wall_s, done / std::max(1e-6, wall_s), read_npu_freq_mhz(),
                     tracker.is_zero_copy() ? 1 : 0, use_nv12 ? "NV12-direct" : "BGR");
        if (tracker.is_loaded() && done > 0) {
            auto pct = [](std::vector<double> v, double p) {
                std::sort(v.begin(), v.end());
                const size_t idx = std::min(v.size() - 1, static_cast<size_t>(p * (v.size() - 1)));
                return v[idx];
            };
            std::fprintf(stderr,
                         "[BENCH] track: mean=%.2fms p50=%.2fms p95=%.2fms p99=%.2fms "
                         "(crop=%.2fms rknn=%.2fms [p95=%.2fms] post=%.2fms)\n",
                         sum_total / done, pct(totals, 0.50), pct(totals, 0.95), pct(totals, 0.99),
                         sum_crop / done, sum_rknn / done, pct(rknns, 0.95), sum_post / done);
            std::fprintf(stderr,
                         "[BENCH] accuracy: TRACKING=%d/%d (%.1f%%) avg_cls=%.3f avg_sep=%.3f\n",
                         tracking_ok, done, 100.0 * tracking_ok / done, sum_cls / done, sum_sep / done);
            if (fc_cfg.enabled) {
                std::fprintf(stderr,
                             "[BENCH] PN+Est+Ctrl: mean=%.1fus (%.4fms) cmds=%d phase=%s "
                             "last(a_lat=%+.2f a_lon=%.2f a_z=%+.2f R=%+.1fdeg P=%+.1fdeg THR=%.3f)\n",
                             sum_pn_us / done, (sum_pn_us / done) * 0.001, pn_cmds,
                             lt::flight_phase_to_string(last_fc.phase),
                             last_fc.a_lat, last_fc.a_lon, last_fc.a_z,
                             last_fc.roll_cmd_rad * 57.2957795, last_fc.pitch_cmd_rad * 57.2957795,
                             last_fc.thrust_cmd);
            }
        }
        if (fc_cfg.enabled) flight_ctrl.stop();
        return 0;
    }

    std::mutex roi_mu;
    bool has_new_roi = false;
    bool do_reset = false;
    double roi_cx = 0.0, roi_cy = 0.0, roi_w = 0.0, roi_h = 0.0;

    lt::MjpegServer server(host, port, quality);
    server.set_callbacks(
        [&](const lt::RoiRequest& r) {
            const double w = std::clamp(r.nw * source.width(), 12.0, static_cast<double>(source.width()));
            const double h = std::clamp(r.nh * source.height(), 12.0, static_cast<double>(source.height()));
            const double cx = std::clamp((r.nx + r.nw * 0.5) * source.width(), w * 0.5, source.width() - w * 0.5);
            const double cy = std::clamp((r.ny + r.nh * 0.5) * source.height(), h * 0.5, source.height() - h * 0.5);
            std::lock_guard<std::mutex> lk(roi_mu);
            roi_cx = cx; roi_cy = cy; roi_w = w; roi_h = h;
            has_new_roi = true;
            do_reset = false;
            std::fprintf(stderr, "[ROI] Queued center=(%.1f, %.1f) size=(%.1f, %.1f)\n", cx, cy, w, h);
        },
        [&]() {
            std::lock_guard<std::mutex> lk(roi_mu);
            has_new_roi = false;
            do_reset = true;
            std::fprintf(stderr, "[ROI] Reset requested\n");
        });

    if (!headless) {
        if (!server.start()) {
            std::fprintf(stderr, "[INIT] Failed to start MJPEG server on %s:%d\n", host.c_str(), port);
            return 1;
        }
    }

    std::fprintf(stderr, "[RUN] Ready! peak=%d tpl_mem=%d log_kf=%d spiral=%d pipeline=%s headless=%d NPU=%d MHz\n",
                 policy.peak_separation_enabled, policy.template_memory_enabled,
                 policy.log_box_filter_enabled, policy.spiral_recovery_enabled,
                 use_nv12 ? "NV12-direct" : "BGR", headless ? 1 : 0, read_npu_freq_mhz());

    if (pace_fps < 0.0) {
        pace_fps = (src_cfg.kind == lt::SourceKind::V4L2) ? 0.0 : 30.0;
    }

    std::vector<uint8_t> bgr;
    lt::Nv12Frame nv12{};
    bool tracking_active = false;
    int npu_mhz = read_npu_freq_mhz();
    int tick = 0;
    auto next_frame_due = std::chrono::steady_clock::now();

    while (!g_stop.load()) {
        if (pace_fps > 0.0) {
            const auto now_tp = std::chrono::steady_clock::now();
            if (now_tp < next_frame_due) {
                std::this_thread::sleep_until(next_frame_due);
            }
            const auto period = std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                std::chrono::duration<double>(1.0 / pace_fps));
            next_frame_due = std::max(now_tp, next_frame_due) + period;
        }
        double ts = 0.0;
        if (use_nv12) {
            if (!source.acquire_nv12(nv12)) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
                continue;
            }
            ts = nv12.timestamp_s;
        } else {
            if (!source.read_bgr(bgr, &ts)) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
                continue;
            }
        }
        if ((++tick % 30) == 0) npu_mhz = read_npu_freq_mhz();

        bool init_now = false;
        bool reset_now = false;
        double qcx = 0, qcy = 0, qw = 0, qh = 0;
        {
            std::lock_guard<std::mutex> lk(roi_mu);
            if (do_reset) { reset_now = true; do_reset = false; }
            if (has_new_roi) { init_now = true; has_new_roi = false; qcx = roi_cx; qcy = roi_cy; qw = roi_w; qh = roi_h; }
        }

        if (reset_now) {
            tracker.reset_state();
            tracking_active = false;
            if (fc_cfg.enabled) flight_ctrl.on_tracking_stop(now_mono_s(), false);
        }

        lt::PreviewStatus ps{};
        ps.npu_freq_mhz = npu_mhz;
        lt::TrackResult tr{};
        lt::FlightCommandSnapshot fc_snap{};

        if (tracker.is_loaded()) {
            if (init_now) {
                tr = use_nv12
                         ? tracker.init_nv12(nv12.data, nv12.width, nv12.height, qcx, qcy, qw, qh, ts,
                                             nv12.w_stride, nv12.h_stride)
                         : tracker.init(bgr.data(), source.width(), source.height(), qcx, qcy, qw, qh, ts);
                tracking_active = (tr.status != lt::TrackerStatus::IDLE);
                if (fc_cfg.enabled && tracking_active) {
                    flight_ctrl.on_tracking_start(ts);
                }
            } else if (tracking_active) {
                tr = use_nv12
                         ? tracker.track_nv12(nv12.data, nv12.width, nv12.height, ts,
                                              nv12.w_stride, nv12.h_stride)
                         : tracker.track(bgr.data(), source.width(), source.height(), ts);
                if (fc_cfg.enabled) {
                    fc_snap = flight_ctrl.on_track_result(tr, ts, now_mono_s());
                }
            }
            if (fc_cfg.enabled) {
                flight_ctrl.tick_watchdog(now_mono_s());
                if (!tracking_active) fc_snap = flight_ctrl.snapshot();
                ps.has_pn = true;
                ps.pn_phase = lt::flight_phase_to_string(fc_snap.phase);
                ps.mavlink_connected = fc_snap.mavlink_connected;
                ps.clock_locked = fc_snap.clock_locked;
                ps.pn_a_lat = fc_snap.a_lat;
                ps.pn_a_lon = fc_snap.a_lon;
                ps.pn_a_z = fc_snap.a_z;
                ps.pn_t_go = fc_snap.t_go;
                ps.pn_roll_deg = fc_snap.roll_cmd_rad * 57.2957795;
                ps.pn_pitch_deg = fc_snap.pitch_cmd_rad * 57.2957795;
                ps.pn_thrust = fc_snap.thrust_cmd;
            }
            if (tracking_active) {
                ps.state = lt::status_to_string(tr.status);
                ps.tracking = true;
                ps.score = tr.cls_score; ps.has_score = true;
                ps.peak_separation = tr.peak_separation; ps.has_peak_sep = true;
                ps.track_ms = tr.total_ms; ps.rknn_ms = tr.rknn_ms; ps.crop_ms = tr.crop_ms; ps.has_timing = true;
                ps.active_template_index = tr.active_template_index;
                ps.recovery_scan = tr.recovery_scan;
            } else {
                ps.state = "IDLE (drag box)";
            }
        } else {
            ps.state = "VIDEO ONLY (no RKNN models)";
        }

        if (!headless) {
            if (!use_nv12) {
                if (tracker.is_loaded() && tracking_active) {
                    uint8_t b = 50, g = 235, r = 50;
                    if (tr.status == lt::TrackerStatus::UNCERTAIN) { b = 0; g = 220; r = 255; }
                    else if (tr.status == lt::TrackerStatus::LOST) { b = 40; g = 40; r = 240; }
                    lt::RgaOps::draw_box_bgr(bgr.data(), source.width(), source.height(),
                                             tr.cx, tr.cy, tr.w, tr.h, b, g, r, 2, fixed_box_px);
                } else if (!tracker.is_loaded() && init_now) {
                    lt::RgaOps::draw_box_bgr(bgr.data(), source.width(), source.height(),
                                             qcx, qcy, qw, qh, 0, 220, 255, 2, fixed_box_px);
                }
                server.publish_bgr(bgr.data(), source.width(), source.height(), ps);
            } else if (server.has_clients()) {
                // Lazy NV12->BGR conversion ONLY while a browser is actively streaming /camera.mjpg!
                rga.nv12_to_bgr(nv12.data, nv12.width, nv12.height, bgr, nv12.w_stride, nv12.h_stride);
                if (tracker.is_loaded() && tracking_active) {
                    uint8_t b = 50, g = 235, r = 50;
                    if (tr.status == lt::TrackerStatus::UNCERTAIN) { b = 0; g = 220; r = 255; }
                    else if (tr.status == lt::TrackerStatus::LOST) { b = 40; g = 40; r = 240; }
                    lt::RgaOps::draw_box_bgr(bgr.data(), source.width(), source.height(),
                                             tr.cx, tr.cy, tr.w, tr.h, b, g, r, 2, fixed_box_px);
                } else if (!tracker.is_loaded() && init_now) {
                    lt::RgaOps::draw_box_bgr(bgr.data(), source.width(), source.height(),
                                             qcx, qcy, qw, qh, 0, 220, 255, 2, fixed_box_px);
                }
                server.publish_bgr(bgr.data(), source.width(), source.height(), ps);
            } else {
                // Zero clients connected: skip NV12->BGR conversion & JPEG encoding completely!
                server.publish_status(ps);
            }
        }

        if (use_nv12) source.release_nv12(nv12);
    }

    if (fc_cfg.enabled) flight_ctrl.stop();
    if (!headless) server.stop();
    source.close();
    return 0;
}

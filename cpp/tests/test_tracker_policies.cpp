#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <set>
#include <vector>

#include "attitude_sync.hpp"
#include "box_filter.hpp"
#include "camera_model.hpp"
#include "clock_sync.hpp"
#include "ekf_filters.hpp"
#include "flight_controller.hpp"
#include "mavlink_uart.hpp"
#include "pn_guidance.hpp"
#include "recovery_policy.hpp"
#include "rga_ops.hpp"
#include "target_estimator.hpp"
#include "template_memory.hpp"

using namespace lt;

static void test_box_filter() {
    PositionFilter pf(80.0);
    pf.reset(100.0);
    for (int step = 1; step <= 200; ++step) {
        const double meas = 100.0 + step * 2.0 + (step == 50 ? 200.0 : 0.0);
        pf.correct(meas, 1.0 / 30.0, 0.25);
        assert(pf.p00() >= 0.0);
        assert(pf.p11() > 0.0);
        assert(pf.p00() * pf.p11() + 1e-9 >= pf.p01() * pf.p01());
    }

    // predict(dt) extrapolates center only, never scale!
    BoxFilter bf;
    bf.reset(100.0, 200.0, 50.0, 40.0);
    for (int i = 1; i < 10; ++i) {
        bf.correct(100.0 + 10.0 * i, 200.0 - 5.0 * i,
                   50.0 * std::pow(1.03, i), 40.0 * std::pow(1.03, i),
                   0.1, 2.0, 0.002);
    }
    const BoxEstimate e0 = bf.predict(0.0);
    const BoxEstimate e1 = bf.predict(0.2);
    assert(e1.x > e0.x);
    assert(e1.y < e0.y);
    assert(std::abs(e1.width - e0.width) < 1e-9);
    assert(std::abs(e1.height - e0.height) < 1e-9);

    // Robust scale correction dampens single 2.5x outlier
    bf.reset(300.0, 200.0, 100.0, 100.0);
    for (int i = 0; i < 10; ++i) bf.correct(300.0, 200.0, 100.0, 100.0, 1.0 / 30.0, 2.0, 0.002);
    const BoxEstimate outlier = bf.correct(300.0, 200.0, 250.0, 250.0, 1.0 / 30.0, 2.0, 0.002);
    assert(outlier.width < 130.0 && outlier.height < 130.0);
    std::printf("[PASS] test_box_filter\n");
}

static void test_template_memory_center_interior() {
    // Build an 8x8x4 NHWC tensor: center 4x4 = [1,0,0,0], outer ring (background) = [0,1,0,0]
    FeatureTensor anchor;
    anchor.h = 8; anchor.w = 8; anchor.c = 4; anchor.is_nhwc = true;
    anchor.data.assign(8 * 8 * 4, 0.0f);
    FeatureTensor moved_bg = anchor;
    FeatureTensor wrong_obj = anchor;

    for (int y = 0; y < 8; ++y) {
        for (int x = 0; x < 8; ++x) {
            const bool inside = (y >= 2 && y < 6 && x >= 2 && x < 6);
            const size_t base = (static_cast<size_t>(y) * 8 + x) * 4;
            if (inside) {
                anchor.data[base + 0] = 1.0f;
                moved_bg.data[base + 0] = 1.0f;
                wrong_obj.data[base + 2] = 1.0f;
            } else {
                anchor.data[base + 1] = 1.0f;
                moved_bg.data[base + 3] = 1.0f;  // Completely different background!
                wrong_obj.data[base + 1] = 1.0f; // Same background, wrong object!
            }
        }
    }

    // Center 4x4 interior ignores background swap (1.0) and rejects wrong object (0.0)!
    const double sim_same = template_cosine_similarity(anchor, moved_bg);
    const double sim_wrong = template_cosine_similarity(anchor, wrong_obj);
    assert(sim_same > 0.99);
    assert(sim_wrong < 0.01);

    TemplateMemory mem(0.1, 3, 5, 0.40);
    mem.reset(anchor);
    assert(!mem.should_capture(1, true));
    assert(!mem.should_capture(2, true));
    assert(mem.should_capture(3, true));

    // Slightly evolved object feature updates EMA without mutating anchor
    FeatureTensor evolved = anchor;
    for (int y = 2; y < 6; ++y) {
        for (int x = 2; x < 6; ++x) {
            const size_t base = (static_cast<size_t>(y) * 8 + x) * 4;
            evolved.data[base + 0] = 0.9f;
            evolved.data[base + 2] = 0.3f;
        }
    }
    double sim = 0.0;
    assert(mem.try_update_adaptive(evolved, 3, &sim));
    assert(sim > 0.8);
    assert(mem.has_adaptive());
    assert(mem.anchor().data == anchor.data);
    assert(mem.verify_recovery_candidate(moved_bg));
    assert(!mem.verify_recovery_candidate(wrong_obj));
    std::printf("[PASS] test_template_memory_center_interior\n");
}

static void test_recovery_policy() {
    // 3x3 map has zero remote cells outside +-2 -> fixes RV1106 sentinel bug (alt=0.0, sep <= 1.0)
    float tiny[9];
    for (float& v : tiny) v = 0.8f;
    const auto r_tiny = compute_peak_separation(tiny, 3, 3, 1, 1, 2);
    assert(!r_tiny.found_alt && r_tiny.alternative == 0.0 && r_tiny.separation <= 1.0);

    // Flat covered lens 16x16 -> separation == 0.0
    std::vector<float> flat(256, 0.88f);
    const auto r_flat = compute_peak_separation(flat.data(), 16, 16, 8, 8, 2);
    assert(r_flat.found_alt && std::abs(r_flat.separation) < 1e-6);

    // Sharp peak -> separation == 0.94
    std::vector<float> sharp(256, 0.04f);
    sharp[8 * 16 + 8] = 0.98f;
    const auto r_sharp = compute_peak_separation(sharp.data(), 16, 16, 8, 8, 2);
    assert(r_sharp.separation > 0.93);

    // Spiral uniqueness
    std::set<std::pair<int, int>> seen;
    for (int i = 0; i < 20; ++i) seen.insert(recovery_spiral_cell(5, 4, 2, 1, i));
    assert(seen.size() == 20);

    // 3-scale tile deduplication
    const auto t0 = scale_aware_recovery_tile(1280, 720, 80.0, 60.0, 0, 256, 128, 640.0, 360.0);
    assert(t0.tile_count > 1 && t0.side > 96);
    const auto t_big = scale_aware_recovery_tile(320, 240, 300.0, 220.0, 0, 256, 128);
    assert(t_big.tile_count == 1 && t_big.side == 320);

    // Anisotropic footprint exclusion (wide 9x5 plateau around (8,8)) must not self-reject
    std::vector<float> wide(256, 0.02f);
    for (int r = 6; r <= 10; ++r)
        for (int c = 4; c <= 12; ++c) wide[r * 16 + c] = 0.96f;
    wide[8 * 16 + 8] = 0.998f;
    assert(compute_peak_separation(wide.data(), 16, 16, 8, 8, 2, 2).separation < 0.05);
    assert(compute_peak_separation(wide.data(), 16, 16, 8, 8, 3, 5).separation > 0.90);

    // Anti-inflation aspect-ratio leash + per-frame clamp over 30 vertical inflation frames
    double w = 60.0, h = 60.0;
    const double init_ar = w / h;
    for (int i = 0; i < 30; ++i) {
        auto [nw, nh] = clamp_box_aspect_and_step(60.0, 240.0, w, h, 0.18, init_ar);
        w = nw; h = nh;
        const double ar = w / h;
        assert(ar >= init_ar * 0.65 - 1e-6 && ar <= init_ar * 1.55 + 1e-6);
    }
    // Uniform approach growth still scales freely
    double uw = 60.0, uh = 60.0;
    for (int i = 0; i < 40; ++i) {
        auto [nw, nh] = clamp_box_aspect_and_step(uw * 1.4, uh * 1.4, uw, uh, 0.18, 1.0);
        uw = nw; uh = nh;
    }
    assert(uw > 150.0 && std::abs(uw / uh - 1.0) < 1e-6);

    // Crisp centered lock vs covered lens peak separation threshold
    assert(effective_peak_separation_threshold(0.10, false, 0.99, true, 0.01) <= 0.031);
    assert(effective_peak_separation_threshold(0.10, false, 0.94, true, 0.81) >= 0.099);
    assert(effective_peak_separation_threshold(0.10, true, 0.99, true, 0.01) >= 0.099);

    // ClockSync survives 35ms transient RTT while keeping min-RTT precision
    ClockSync cs;
    for (int i = 0; i < 4; ++i) {
        const double sent = 100.0 + i * 0.5;
        const int64_t tok = cs.request(sent);
        const double rtt = (i == 3) ? 0.035 : 0.004;
        const int64_t remote_ns = static_cast<int64_t>((sent + rtt * 0.5 + 5.0) * 1e9);
        assert(cs.observe(tok, remote_ns, sent + rtt));
    }
    assert(cs.locked(102.0));
    assert(cs.uncertainty() < 0.005);

    std::printf("[PASS] test_recovery_policy\n");
}

static void test_rga_ops_subwindow_and_nv12() {
    RgaOps rga;
    const int w = 160, h = 120;
    std::vector<uint8_t> bgr(static_cast<size_t>(w) * h * 3, 50);
    // Bright marker at top-left corner (0..20, 0..20) to verify border padding works without OOB
    for (int y = 0; y < 20; ++y) {
        for (int x = 0; x < 20; ++x) {
            bgr[(y * w + x) * 3 + 2] = 240;
        }
    }
    std::vector<uint8_t> patch;
    rga.get_subwindow_bgr(bgr.data(), w, h, 5.0, 5.0, 64, 48, {10.0f, 20.0f, 30.0f}, patch);
    assert(patch.size() == 64 * 64 * 3);
    // Top-left of patch is padded with avg_chans (10, 20, 30)
    assert(patch[0] == 10 && patch[1] == 20 && patch[2] == 30);

    // NV12 -> BGR smoke test
    std::vector<uint8_t> nv12(static_cast<size_t>(w) * h * 3 / 2, 128);
    std::vector<uint8_t> conv_bgr;
    assert(rga.nv12_to_bgr(nv12.data(), w, h, conv_bgr));
    assert(conv_bgr.size() == static_cast<size_t>(w) * h * 3);

    // Reticle drawing check: outer corner brackets + open-center crosshair
    std::vector<uint8_t> hud(static_cast<size_t>(w) * h * 3, 100);
    RgaOps::draw_box_bgr(hud.data(), w, h, 80.0, 60.0, 40.0, 40.0, 50, 235, 50, 2, 0);
    // Exact center (80,60) must remain open (not occluded)
    assert(hud[(60 * w + 80) * 3 + 1] == 100);
    // Crosshair right arm (80+8, 60) must be bright green
    assert(hud[(60 * w + 88) * 3 + 1] == 235);
    // Outer top-left bracket at (80 - 24, 60 - 24) = (56, 36) must be bright green
    assert(hud[(36 * w + 56) * 3 + 1] == 235);
    // Fixed visual size mode check
    std::vector<uint8_t> hud_fix(static_cast<size_t>(w) * h * 3, 100);
    RgaOps::draw_box_bgr(hud_fix.data(), w, h, 80.0, 60.0, 14.0, 14.0, 50, 235, 50, 2, 60);
    assert(hud_fix[(30 * w + 50) * 3 + 1] == 235);  // 80 - 30 = 50, 60 - 30 = 30
    std::printf("[PASS] test_rga_ops_subwindow_and_nv12 (rga=%d)\n", rga.rga_available() ? 1 : 0);
}

static void test_rga_direct_nv12_roi_crop() {
    RgaOps rga;
    const int w = 1280, h = 720;
    std::vector<uint8_t> bgr(static_cast<size_t>(w) * h * 3);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t idx = (static_cast<size_t>(y) * w + x) * 3;
            bgr[idx + 0] = static_cast<uint8_t>((x * 200) / w + 20);
            bgr[idx + 1] = static_cast<uint8_t>((y * 200) / h + 20);
            bgr[idx + 2] = static_cast<uint8_t>(((x + y) * 180) / (w + h) + 30);
        }
    }
    // High-contrast colored square at center (640, 360)
    for (int y = 300; y < 420; ++y) {
        for (int x = 580; x < 700; ++x) {
            const size_t idx = (static_cast<size_t>(y) * w + x) * 3;
            bgr[idx + 0] = 35;   // B
            bgr[idx + 1] = 210;  // G
            bgr[idx + 2] = 230;  // R
        }
    }

    std::vector<uint8_t> nv12;
    RgaOps::bgr_to_nv12(bgr.data(), w, h, nv12);

    // 1. Check mean estimation accuracy (NV12 vs BGR)
    const auto mean_bgr = RgaOps::compute_mean_bgr(bgr.data(), w, h);
    const auto mean_nv12 = RgaOps::compute_mean_nv12(nv12.data(), w, h);
    for (int c = 0; c < 3; ++c) {
        assert(std::abs(mean_bgr[c] - mean_nv12[c]) < 4.0f);
    }

    // 2. Interior crop accuracy: direct NV12->RGB (256x256) vs BGR->swap->RGB
    std::vector<uint8_t> ref_patch, nv12_rgb_patch, nv12_bgr_patch;
    rga.get_subwindow_bgr(bgr.data(), w, h, 640.0, 360.0, 256, 360, mean_bgr, ref_patch);
    rga.get_subwindow_nv12(nv12.data(), w, h, 640.0, 360.0, 256, 360, mean_nv12, false, nv12_bgr_patch);
    rga.get_subwindow_nv12(nv12.data(), w, h, 640.0, 360.0, 256, 360, mean_nv12, true, nv12_rgb_patch);
    assert(nv12_bgr_patch.size() == 256 * 256 * 3);
    assert(nv12_rgb_patch.size() == 256 * 256 * 3);

    double sum_abs_bgr = 0.0, sum_abs_rgb = 0.0;
    const size_t n_px = 256 * 256;
    for (size_t i = 0; i < n_px; ++i) {
        sum_abs_bgr += std::abs(int(ref_patch[i * 3 + 0]) - int(nv12_bgr_patch[i * 3 + 0]));
        sum_abs_bgr += std::abs(int(ref_patch[i * 3 + 1]) - int(nv12_bgr_patch[i * 3 + 1]));
        sum_abs_bgr += std::abs(int(ref_patch[i * 3 + 2]) - int(nv12_bgr_patch[i * 3 + 2]));
        // RGB must match swapped ref_patch (R,G,B vs B,G,R)
        sum_abs_rgb += std::abs(int(ref_patch[i * 3 + 2]) - int(nv12_rgb_patch[i * 3 + 0]));
        sum_abs_rgb += std::abs(int(ref_patch[i * 3 + 1]) - int(nv12_rgb_patch[i * 3 + 1]));
        sum_abs_rgb += std::abs(int(ref_patch[i * 3 + 0]) - int(nv12_rgb_patch[i * 3 + 2]));
    }
    const double mae_bgr = sum_abs_bgr / (n_px * 3.0);
    const double mae_rgb = sum_abs_rgb / (n_px * 3.0);
    assert(mae_bgr < 6.0 && mae_rgb < 6.0);

    // 3. Border-padded crop (cx=10, cy=10) + odd 127x127 Init crop
    std::vector<uint8_t> pad_patch, init_patch;
    rga.get_subwindow_nv12(nv12.data(), w, h, 10.0, 10.0, 256, 200, {12.0f, 34.0f, 56.0f}, true, pad_patch);
    assert(pad_patch.size() == 256 * 256 * 3);
    // Top-left pixel must be RGB-ordered avg_chans (56, 34, 12)
    assert(pad_patch[0] == 56 && pad_patch[1] == 34 && pad_patch[2] == 12);

    rga.get_subwindow_nv12(nv12.data(), w, h, 640.0, 360.0, 127, 180, mean_nv12, true, init_patch);
    assert(init_patch.size() == 127 * 127 * 3);

    // 4. Microbenchmark: 1280x720 NV12 -> full BGR + BGR crop + RGB swap vs direct NV12->RGB ROI
    using Clock = std::chrono::steady_clock;
    constexpr int kIters = 100;
    std::vector<uint8_t> full_bgr, tmp_patch;
    // Warmup
    rga.nv12_to_bgr(nv12.data(), w, h, full_bgr);
    rga.get_subwindow_bgr(full_bgr.data(), w, h, 640.0, 360.0, 256, 360, mean_bgr, tmp_patch);
    rga.get_subwindow_nv12(nv12.data(), w, h, 640.0, 360.0, 256, 360, mean_nv12, true, nv12_rgb_patch);

    const auto t0 = Clock::now();
    for (int i = 0; i < kIters; ++i) {
        rga.nv12_to_bgr(nv12.data(), w, h, full_bgr);
        rga.get_subwindow_bgr(full_bgr.data(), w, h, 640.0, 360.0, 256, 360, mean_bgr, tmp_patch);
        for (size_t p = 0; p + 2 < tmp_patch.size(); p += 3) std::swap(tmp_patch[p], tmp_patch[p + 2]);
    }
    const double old_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / kIters;

    const auto t1 = Clock::now();
    for (int i = 0; i < kIters; ++i) {
        rga.get_subwindow_nv12(nv12.data(), w, h, 640.0, 360.0, 256, 360, mean_nv12, true, nv12_rgb_patch);
    }
    const double new_ms = std::chrono::duration<double, std::milli>(Clock::now() - t1).count() / kIters;

    std::printf("[PASS] test_rga_direct_nv12_roi_crop (mae_bgr=%.2f mae_rgb=%.2f | 720p old=%.2fms vs direct_nv12=%.2fms)\n",
                mae_bgr, mae_rgb, old_ms, new_ms);
}

static void test_camera_model_and_geometry() {
    CameraModel cam = CameraModel::from_fov(1280, 720, 65.56);
    cam.dist = {-0.18, 0.04, 0.001, -0.001, -0.01};

    // Distort -> Undistort round-trip precision (< 1e-8 px)
    const Point2d ideal{910.0, 220.0};
    const Point2d dist = cam.distort_pixel(ideal.x, ideal.y);
    const Point2d back = cam.undistort_pixel(dist.x, dist.y);
    assert(std::abs(back.x - ideal.x) < 1e-8 && std::abs(back.y - ideal.y) < 1e-8);

    // roll_leveled_angles sign & inverse round-trip
    const auto [yaw0, pitch0] = roll_leveled_angles(740.0, 260.0, cam.fx, cam.fy, cam.cx, cam.cy, 0.0);
    assert(yaw0 > 0.0 && pitch0 > 0.0);  // right of center -> +yaw, above center -> +pitch
    const double roll = 0.35;
    const auto [yaw_r, pitch_r] = roll_leveled_angles(740.0, 260.0, cam.fx, cam.fy, cam.cx, cam.cy, roll);
    const Point2d off = roll_unleveled_pixel_offset(yaw_r, pitch_r, cam.fx, cam.fy, roll);
    assert(std::abs((cam.cx + off.x) - 740.0) < 1e-9);
    assert(std::abs((cam.cy + off.y) - 260.0) < 1e-9);

    // Undistorted box area measurement
    const BoxMeasurement bm = cam.measure_box(640.0, 360.0, 100.0, 80.0);
    assert(bm.valid && bm.undistorted_area > 7000.0 && bm.undistorted_area < 9500.0);
    std::printf("[PASS] test_camera_model_and_geometry\n");
}

static void test_clock_sync_and_attitude_sync() {
    ClockSync cs;
    const double true_offset = 1000.0;  // host_s = fcu_s + 1000
    for (int i = 0; i < 3; ++i) {
        const double t_send = 1010.0 + i * 0.1;
        const int64_t tok = cs.request(t_send);
        const double t_recv = t_send + 0.004;
        const int64_t fcu_ns = static_cast<int64_t>(((t_send + t_recv) * 0.5 - true_offset) * 1e9);
        assert(cs.observe(tok, fcu_ns, t_recv));
    }
    assert(cs.locked(1010.3));
    assert(std::abs(cs.offset() - true_offset) < 0.002);

    // High-RTT outlier must be rejected
    const int64_t bad_tok = cs.request(1010.4);
    assert(!cs.observe(bad_tok, 10400000000LL, 1010.5));

    // Map boot_ms -> monotonic time
    const auto bs = cs.boot_seconds(10500u, 1010.502);
    const auto mt = cs.map_time(bs, 1010.502);
    assert(mt.has_value() && std::abs(*mt - 1010.5) < 0.003);

    // AttitudeSynchronizer shortest-arc yaw interpolation across +-pi
    AttitudeSynchronizer sync(100);
    sync.reset(true);
    AttitudeSample a1{0.1, -0.1, 3.10, 0.0, 0.0, 0.0};
    AttitudeSample a2{0.2, -0.2, -3.10, 0.0, 0.0, 0.0};
    assert(sync.add_sample(1.0, a1));
    assert(sync.add_sample(1.1, a2));
    const auto mid = sync.get_interpolated_at_time(1.05);
    assert(mid.has_value());
    assert(std::abs(mid->roll - 0.15) < 1e-6);
    assert(std::abs(std::abs(mid->yaw) - 3.14159265) < 0.01);  // wrapped via pi, NOT 0!
    std::printf("[PASS] test_clock_sync_and_attitude_sync\n");
}

static void test_ekf_and_pn_guidance() {
    ContinuousEKF ekf(0.003, 0.1, 150);
    ekf.set_time(10.0);
    // Target moving at +0.2 rad/s in inertial frame while drone yaw rate is 0
    for (int i = 1; i <= 20; ++i) {
        const double t = 10.0 + i * 0.02;
        ekf.predict(0.02, t, 0.0);
        if (i % 2 == 0) {
            const double t_cap = t - 0.01;  // delayed vision measurement
            const double z = 0.2 * (t_cap - 10.0);
            const auto nis = ekf.delayed_update(z, t_cap);
            assert(nis.has_value() && *nis < 5.0);
        }
    }
    const auto [ang, rate] = ekf.get_state();
    assert(ang > 0.02 && rate > 0.05);

    PixelScaleEKF sekf(20.0);
    sekf.init_value(50.0);
    for (int i = 1; i <= 15; ++i) {
        sekf.predict(0.033);
        sekf.update(50.0 + i * 1.0);
    }
    const auto [sc, srate] = sekf.get_state();
    assert(sc > 55.0 && srate > 10.0);

    ProportionalNavigationLaw pn;
    const PnOutput o1 = pn.compute(1.0, 0.15, 0.10, 10.0, 80.0, 5.0, true);
    assert(o1.a_lat > 2.0 && o1.a_z > 2.0 && o1.smoothed_a_lon > 2.5);
    // Sprint acceleration engages when t_go < 2.0s, bounded by slew rate
    const PnOutput o2 = pn.compute(1.05, 0.15, 0.10, 10.0, 40.0, 40.0, true);
    assert(o2.t_go < 15.0 && o2.smoothed_a_lon >= o1.smoothed_a_lon);
    std::printf("[PASS] test_ekf_and_pn_guidance\n");
}

static void test_mavlink_protocol_and_flight_pipeline() {
    FlightControlConfig cfg;
    cfg.enabled = true;
    cfg.dry_run = false;
    cfg.static_debug = true;
    cfg.stable_frame_threshold = 3;
    FlightControlPipeline fc(cfg, 1280, 720);

    std::vector<uint32_t> tx_msg_ids;
    std::vector<std::vector<uint8_t>> tx_packets;
    fc.mavlink().set_tx_hook([&](const uint8_t* data, size_t len) {
        assert(len >= 8 && data[0] == 0xFEu);
        const uint8_t plen = data[1];
        assert(len == static_cast<size_t>(plen) + 8u);
        const uint8_t msgid = data[5];
        uint16_t crc = 0xFFFFu;
        for (size_t i = 1; i < static_cast<size_t>(plen) + 6u; ++i) mav::crc_accumulate(data[i], crc);
        mav::crc_accumulate(mav::crc_extra_for(msgid), crc);
        assert(data[6u + plen] == static_cast<uint8_t>(crc & 0xFFu));
        assert(data[7u + plen] == static_cast<uint8_t>((crc >> 8) & 0xFFu));
        tx_msg_ids.push_back(msgid);
        tx_packets.emplace_back(data, data + len);
    });

    auto make_hb = [&](uint32_t custom_mode, uint8_t autopilot, uint8_t sys, uint8_t comp) {
        uint8_t pl[9]{};
        std::memcpy(pl, &custom_mode, 4);
        pl[4] = 2;  // quadrotor
        pl[5] = autopilot;
        pl[6] = 129;  // armed + custom mode
        return fc.mavlink().build_v1_packet(mav::kMsgHeartbeat, pl, 9, sys, comp);
    };

    // 1. GCS heartbeat (autopilot=8 INVALID) must be ignored; real FCU (sys=1,comp=1) learned
    const auto gcs_hb = make_hb(0, mav::kMavAutopilotInvalid, 255, 190);
    fc.mavlink().feed_rx_bytes(gcs_hb.data(), gcs_hb.size(), 100.0);
    assert(fc.mavlink().telemetry().target_system == 0);

    const auto ap_hb = make_hb(mav::kCopterModeGuidedNoGps, 3, 1, 1);
    fc.mavlink().feed_rx_bytes(ap_hb.data(), ap_hb.size(), 100.01);
    assert(fc.mavlink().telemetry().target_system == 1);
    assert(fc.mavlink().telemetry().current_mode_id == mav::kCopterModeGuidedNoGps);

    // 2. Test MAVLink v2 (0xFD) PARAM_VALUE decoding (MOT_THST_HOVER = 0.37) + GUID_OPTIONS = 8
    auto make_param_v2 = [&](const char* name, float val) {
        uint8_t pl[25]{};
        std::memcpy(pl, &val, 4);
        std::memcpy(pl + 8, name, std::min<size_t>(16, std::strlen(name)));
        pl[24] = 9;
        // Trim trailing zeros like real MAVLink v2
        uint8_t vlen = 25;
        while (vlen > 1 && pl[vlen - 1] == 0) --vlen;
        std::vector<uint8_t> p(static_cast<size_t>(vlen) + 12u);
        p[0] = 0xFDu; p[1] = vlen; p[2] = 0; p[3] = 0; p[4] = 1; p[5] = 1; p[6] = 1;
        p[7] = mav::kMsgParamValue; p[8] = 0; p[9] = 0;
        std::memcpy(p.data() + 10, pl, vlen);
        uint16_t crc = 0xFFFFu;
        for (size_t i = 1; i < static_cast<size_t>(vlen) + 10u; ++i) mav::crc_accumulate(p[i], crc);
        mav::crc_accumulate(mav::crc_extra_for(mav::kMsgParamValue), crc);
        p[10u + vlen] = static_cast<uint8_t>(crc & 0xFFu);
        p[11u + vlen] = static_cast<uint8_t>((crc >> 8) & 0xFFu);
        return p;
    };
    fc.mavlink().set_guid_options_async(8);
    const auto p_guid = make_param_v2("GUID_OPTIONS", 8.0f);
    fc.mavlink().feed_rx_bytes(p_guid.data(), p_guid.size(), 100.02);
    assert(fc.mavlink().guid_options_confirmed(8));

    // 3. Test compute_attitude_command signs + static_debug thrust lock + vector tilt clamp
    FlightCommandSnapshot cmd{};
    PnOutput pn{};
    pn.a_lat = 2.0;
    pn.smoothed_a_lon = 3.0;
    pn.a_z = 1.0;
    pn.t_go = 5.0;
    fc.compute_attitude_command(100.1, 740.0, 300.0, 0.0, 0.0, pn, cmd);
    assert(cmd.roll_cmd_rad > 0.0);    // +a_lat -> +roll (bank right)
    assert(cmd.pitch_cmd_rad < 0.0);   // +a_lon -> -pitch (pitch nose down to accelerate forward)
    assert(cmd.yaw_cmd_rad > 0.0);     // target right of center -> +yaw
    assert(std::abs(cmd.thrust_cmd - cmd.hover_thrust) < 1e-6);  // static_debug locks thrust to hover!
    assert(std::abs(cmd.hover_thrust - 0.305) < 1e-4);

    // 3b. Load shared QUAD_X_615_SIYI_N7 vehicle profile JSON + check combined 45 deg vector tilt clamp
    PnConfig prof_pn{};
    VehicleControlConfig prof_veh{};
    const bool loaded = load_vehicle_profile_json("configs/vehicle_quad_x_615_siyi_n7.json", prof_pn, prof_veh);
    if (loaded) {
        assert(std::abs(prof_veh.hover_throttle - 0.305) < 1e-4);
        assert(prof_veh.has_thrust_gain && std::abs(prof_veh.thrust_gain_da_z_du - 25.145) < 1e-2);
        assert(std::abs(prof_veh.tilt_limit_deg - 45.0) < 1e-3);
        assert(std::abs(prof_veh.camera_pitch_deg - 0.0) < 1e-3);
        assert(std::abs(prof_pn.n_lat - 3.0) < 1e-3);
        assert(std::abs(prof_pn.n_vert - 3.0) < 1e-3);
        assert(std::abs(prof_pn.drag_coeff - 0.0179) < 1e-4);
    }
    FlightControlConfig clamp_cfg;
    clamp_cfg.enabled = true;
    clamp_cfg.dry_run = true;
    clamp_cfg.vehicle.tilt_limit_deg = 45.0;
    clamp_cfg.vehicle.max_roll_rate = 50.0;
    clamp_cfg.vehicle.max_pitch_rate = 50.0;
    clamp_cfg.vehicle.roll_smooth_tau_s = 0.001;
    clamp_cfg.vehicle.pitch_smooth_tau_s = 0.001;
    clamp_cfg.vehicle.has_thrust_gain = true;
    clamp_cfg.vehicle.thrust_gain_da_z_du = 29.0;
    FlightControlPipeline clamp_fc(clamp_cfg, 1280, 720);
    PnOutput big_pn{};
    big_pn.a_lat = 15.0;
    big_pn.smoothed_a_lon = 15.0;
    big_pn.a_z = 4.0;
    big_pn.t_go = 2.0;
    FlightCommandSnapshot big_cmd{};
    clamp_fc.compute_attitude_command(10.0, 640.0, 360.0, 0.0, 0.0, big_pn, big_cmd);
    assert(std::hypot(big_cmd.roll_cmd_rad, big_cmd.pitch_cmd_rad) <= 45.0 * (3.14159265358979323846 / 180.0) + 1e-3);
    assert(big_cmd.thrust_cmd <= clamp_cfg.vehicle.max_thrust + 1e-6);
    assert(big_cmd.thrust_cmd > clamp_cfg.vehicle.hover_throttle);

    // 3c. Dynamic FOV pitch guard for 0-deg camera: level target caps nose-down pitch above -20 deg
    FlightCommandSnapshot fov_cmd{};
    PnOutput lvl_pn{};
    lvl_pn.a_lat = 0.0;
    lvl_pn.smoothed_a_lon = 10.0;
    lvl_pn.a_z = 0.0;
    lvl_pn.t_go = 10.0;
    clamp_fc.compute_attitude_command(
        10.2, 640.0, 395.0, 0.0, 0.0, lvl_pn, fov_cmd,
        0.0, -2.0 * (3.14159265358979323846 / 180.0), 60.0);
    const double fov_pitch_deg = fov_cmd.pitch_cmd_rad * (180.0 / 3.14159265358979323846);
    assert(fov_pitch_deg > -20.5 && fov_pitch_deg < -13.0);

    // 4. Dry-run full end-to-end LightTrack -> Estimator -> PN -> Attitude pipeline
    FlightControlConfig dry_cfg;
    dry_cfg.enabled = true;
    dry_cfg.dry_run = true;
    dry_cfg.stable_frame_threshold = 3;
    FlightControlPipeline dry_fc(dry_cfg, 1280, 720);
    assert(dry_fc.start());
    dry_fc.on_tracking_start(10.0);
    TrackResult tr{};
    tr.status = TrackerStatus::TRACKING;
    tr.cls_score = 0.98;
    tr.w = 80.0;
    tr.h = 80.0;
    FlightCommandSnapshot last{};
    for (int i = 1; i <= 8; ++i) {
        tr.cx = 640.0 + i * 10.0;
        tr.cy = 360.0 - i * 4.0;
        tr.w = 80.0 + i * 2.0;
        tr.h = 80.0 + i * 2.0;
        const double t_f = 10.0 + i * 0.033;
        last = dry_fc.on_track_result(tr, t_f, t_f + 0.005);
    }
    assert(last.phase == FlightPhase::COORDINATE_PN);
    assert(last.command_sent);
    assert(last.roll_cmd_rad > 0.0 && last.pitch_cmd_rad < 0.0 && last.thrust_cmd > 0.3);
    dry_fc.stop();
    std::printf("[PASS] test_mavlink_protocol_and_flight_pipeline (tx=%zu)\n", tx_msg_ids.size());
}

int main() {
    test_box_filter();
    test_template_memory_center_interior();
    test_recovery_policy();
    test_rga_ops_subwindow_and_nv12();
    test_rga_direct_nv12_roi_crop();
    test_camera_model_and_geometry();
    test_clock_sync_and_attitude_sync();
    test_ekf_and_pn_guidance();
    test_mavlink_protocol_and_flight_pipeline();
    std::printf("ALL C++ TESTS PASSED!\n");
    return 0;
}

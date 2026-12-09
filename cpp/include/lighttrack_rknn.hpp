#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "box_filter.hpp"
#include "recovery_policy.hpp"
#include "rga_ops.hpp"
#include "template_memory.hpp"

namespace lt {

enum class TrackerStatus {
    IDLE = 0,
    TRACKING = 1,
    UNCERTAIN = 2,
    LOST = 3,
};

inline const char* status_to_string(TrackerStatus s) {
    switch (s) {
        case TrackerStatus::TRACKING: return "TRACKING";
        case TrackerStatus::UNCERTAIN: return "UNCERTAIN";
        case TrackerStatus::LOST: return "LOST";
        default: return "IDLE";
    }
}

struct TrackerPolicy {
    bool peak_separation_enabled = true;
    double min_peak_separation = 0.10;
    double ambiguous_peak_separation = 0.20;

    bool template_memory_enabled = true;
    double recovery_min_anchor_similarity = 0.30;
    double template_ema_alpha = 0.05;
    int template_stable_streak = 30;
    int template_update_interval = 90;

    bool log_box_filter_enabled = true;

    bool spiral_recovery_enabled = true;
    double local_recovery_s = 2.0;
    int reacquisition_confirmations = 2;
    double scale_jump_ratio = 1.20;

    double confidence_lost_threshold = 0.69;
    int lost_miss_threshold = 5;
    bool model_expects_rgb = true;
    bool zero_copy_enabled = true;
};

struct TrackResult {
    TrackerStatus status = TrackerStatus::IDLE;
    double cx = 0.0;
    double cy = 0.0;
    double w = 0.0;
    double h = 0.0;
    double cls_score = 0.0;
    double peak_separation = 0.0;
    double alternative_peak = 0.0;
    double anchor_similarity = 1.0;
    bool recovery_scan = false;
    bool reacquired = false;
    int active_template_index = 0;

    // Microsecond-precision stage breakdown (ms).
    double crop_ms = 0.0;
    double rknn_ms = 0.0;
    double post_ms = 0.0;
    double total_ms = 0.0;
};

class LightTrackRknn {
public:
    LightTrackRknn(RgaOps& rga, const TrackerPolicy& policy = TrackerPolicy{});
    ~LightTrackRknn();

    LightTrackRknn(const LightTrackRknn&) = delete;
    LightTrackRknn& operator=(const LightTrackRknn&) = delete;

    // z_core_mask / x_core_mask: 0=AUTO, 1=CORE_0, 2=CORE_1, 3=CORE_0_1
    bool load_models(const std::string& z_model_path,
                     const std::string& x_model_path,
                     int z_core_mask = 2,
                     int x_core_mask = 1);

    void release();
    bool is_loaded() const { return loaded_; }
    bool is_zero_copy() const;

    int exemplar_size() const { return exemplar_size_; }
    int instance_size() const { return instance_size_; }
    int score_size() const { return score_size_; }

    TrackResult init(const uint8_t* bgr, int im_w, int im_h,
                     double cx, double cy, double w, double h,
                     double timestamp_s);

    TrackResult track(const uint8_t* bgr, int im_w, int im_h, double timestamp_s);

    // Direct NV12 path (crops ROI directly from V4L2/MPP NV12 via RGA2, zero full-frame BGR copy).
    TrackResult init_nv12(const uint8_t* nv12, int im_w, int im_h,
                          double cx, double cy, double w, double h,
                          double timestamp_s,
                          int w_stride = 0, int h_stride = 0);

    TrackResult track_nv12(const uint8_t* nv12, int im_w, int im_h,
                           double timestamp_s,
                           int w_stride = 0, int h_stride = 0);

    void reset_state();

private:
    struct Impl;
    Impl* impl_ = nullptr;

    struct FrameInput {
        const uint8_t* data = nullptr;
        int w = 0;
        int h = 0;
        int w_stride = 0;
        int h_stride = 0;
        bool is_nv12 = false;
    };

    TrackResult init_impl(const FrameInput& frame,
                          double cx, double cy, double w, double h,
                          double timestamp_s);
    TrackResult track_impl(const FrameInput& frame, double timestamp_s);

    bool extract_template_feature(const FrameInput& frame,
                                  double cx, double cy, double w, double h,
                                  FeatureTensor& out_feat, double* out_rknn_ms = nullptr);

    bool run_search(const FeatureTensor& z_feat,
                    const std::vector<uint8_t>& x_patch,
                    std::vector<float>& out_cls,
                    std::vector<float>& out_bbox,
                    double* out_rknn_ms = nullptr);

    void build_grids_and_window();
    void clear_pending();

    RgaOps& rga_;
    TrackerPolicy policy_;
    bool loaded_ = false;
    bool cls_outputs_are_logits_ = false;

    int exemplar_size_ = 128;
    int instance_size_ = 256;
    int total_stride_ = 16;
    int score_size_ = 16;
    double context_amount_ = 0.5;
    double penalty_k_ = 0.22;
    double window_influence_ = 0.38;
    double lr_ = 0.18;

    std::vector<float> window_;
    std::vector<float> grid_x_;
    std::vector<float> grid_y_;
    std::vector<uint8_t> z_patch_;
    std::vector<uint8_t> x_patch_;
    std::vector<float> cls_map_;
    std::vector<float> bbox_map_;

    std::array<float, 3> avg_chans_{128.0f, 128.0f, 128.0f};
    TrackerStatus status_ = TrackerStatus::IDLE;
    double target_cx_ = 0.0, target_cy_ = 0.0, target_w_ = 0.0, target_h_ = 0.0;
    double init_aspect_ = 0.0;
    double last_ts_ = -1.0;
    int frame_counter_ = 0;
    int low_conf_streak_ = 0;

    // RV1106 mechanisms
    BoxFilter box_filter_;
    TemplateMemory template_memory_;
    double lost_since_ = -1.0;
    int recovery_attempt_ = 0;
    int recovery_tile_index_ = 0;
    double anchor_cx_ = 0.0, anchor_cy_ = 0.0, anchor_w_ = 0.0, anchor_h_ = 0.0;
    bool has_recovery_anchor_ = false;

    bool pending_valid_ = false;
    int pending_hits_ = 0;
    double pending_cx_ = 0.0, pending_cy_ = 0.0, pending_w_ = 0.0, pending_h_ = 0.0;
    int pending_tpl_idx_ = 0;
    int pending_recovery_side_ = 0;
};

}  // namespace lt

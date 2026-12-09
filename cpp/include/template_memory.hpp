#pragma once

#include <cmath>
#include <cstddef>
#include <vector>

namespace lt {

struct FeatureTensor {
    std::vector<float> data;
    int h = 0;
    int w = 0;
    int c = 0;
    bool is_nhwc = true;

    bool empty() const { return data.empty(); }
};

inline double template_cosine_similarity(const FeatureTensor& a, const FeatureTensor& b) {
    if (a.empty() || a.data.size() != b.data.size()) return -1.0;

    // Focus 4D spatial exemplar maps (e.g. 8x8x96) on the central object interior
    // [H/4 : H-H/4, W/4 : W-W/4] so background context (~75% of z_crop) does not
    // cause false rejections when the target moves onto a different background.
    const bool use_interior = (a.h >= 6 && a.w >= 6 && a.c >= 1 &&
                               a.h == b.h && a.w == b.w && a.c == b.c &&
                               a.is_nhwc == b.is_nhwc &&
                               static_cast<size_t>(a.h) * a.w * a.c == a.data.size());

    double dot = 0.0, aa = 0.0, bb = 0.0;
    if (use_interior) {
        const int y0 = a.h / 4, y1 = a.h - y0;
        const int x0 = a.w / 4, x1 = a.w - x0;
        if (a.is_nhwc) {
            for (int y = y0; y < y1; ++y) {
                for (int x = x0; x < x1; ++x) {
                    const size_t base = (static_cast<size_t>(y) * a.w + x) * a.c;
                    for (int ch = 0; ch < a.c; ++ch) {
                        const double va = a.data[base + ch];
                        const double vb = b.data[base + ch];
                        if (!std::isfinite(va) || !std::isfinite(vb)) return -1.0;
                        dot += va * vb;
                        aa += va * va;
                        bb += vb * vb;
                    }
                }
            }
        } else {
            const size_t hw = static_cast<size_t>(a.h) * a.w;
            for (int ch = 0; ch < a.c; ++ch) {
                const size_t cbase = static_cast<size_t>(ch) * hw;
                for (int y = y0; y < y1; ++y) {
                    const size_t rbase = cbase + static_cast<size_t>(y) * a.w;
                    for (int x = x0; x < x1; ++x) {
                        const double va = a.data[rbase + x];
                        const double vb = b.data[rbase + x];
                        if (!std::isfinite(va) || !std::isfinite(vb)) return -1.0;
                        dot += va * vb;
                        aa += va * va;
                        bb += vb * vb;
                    }
                }
            }
        }
    } else {
        for (size_t i = 0; i < a.data.size(); ++i) {
            const double va = a.data[i];
            const double vb = b.data[i];
            if (!std::isfinite(va) || !std::isfinite(vb)) return -1.0;
            dot += va * vb;
            aa += va * va;
            bb += vb * vb;
        }
    }

    if (aa < 1e-12 || bb < 1e-12) return -1.0;
    return dot / std::sqrt(aa * bb);
}

inline bool admit_trusted_template(double anchor_sim, double nearest_sim,
                                   double min_anchor_sim = 0.25,
                                   double max_nearest_sim = 0.995) {
    return std::isfinite(anchor_sim) && std::isfinite(nearest_sim) &&
           anchor_sim >= min_anchor_sim && nearest_sim < max_nearest_sim;
}

class TemplateMemory {
public:
    explicit TemplateMemory(double ema_alpha = 0.05,
                            int min_stable_streak = 30,
                            int min_update_interval = 90,
                            double min_anchor_sim = 0.40,
                            double admit_anchor_sim = 0.25)
        : ema_alpha_(ema_alpha),
          min_stable_streak_(min_stable_streak),
          min_update_interval_(min_update_interval),
          min_anchor_sim_(min_anchor_sim),
          admit_anchor_sim_(admit_anchor_sim) {}

    void reset(const FeatureTensor& anchor_feat) {
        anchor_ = anchor_feat;
        adaptive_ = FeatureTensor{};
        has_adaptive_ = false;
        stable_streak_ = 0;
        last_update_frame_ = -100000000;
        local_anchor_fallback_ = false;
    }

    bool has_anchor() const { return !anchor_.empty(); }
    bool has_adaptive() const { return has_adaptive_; }
    int adapted_count() const { return has_adaptive_ ? 1 : 0; }
    bool local_anchor_fallback() const { return local_anchor_fallback_; }
    void set_local_anchor_fallback(bool v) { local_anchor_fallback_ = v; }

    const FeatureTensor& anchor() const { return anchor_; }
    const FeatureTensor& adaptive() const { return adaptive_; }

    const FeatureTensor& get_feature(int index) const {
        if (index == 1 && has_adaptive_) return adaptive_;
        return anchor_;
    }

    bool should_capture(int frame_index, bool stable) {
        if (!stable) {
            stable_streak_ = 0;
            return false;
        }
        ++stable_streak_;
        return stable_streak_ >= min_stable_streak_ &&
               (frame_index - last_update_frame_) >= min_update_interval_;
    }

    bool try_update_adaptive(const FeatureTensor& candidate, int frame_index, double* out_sim = nullptr) {
        if (!has_anchor() || candidate.data.size() != anchor_.data.size()) {
            if (out_sim) *out_sim = -1.0;
            return false;
        }
        const double anchor_sim = template_cosine_similarity(anchor_, candidate);
        if (out_sim) *out_sim = anchor_sim;
        const double nearest_sim = has_adaptive_
            ? std::max(anchor_sim, template_cosine_similarity(adaptive_, candidate))
            : anchor_sim;
        if (!admit_trusted_template(anchor_sim, nearest_sim, admit_anchor_sim_)) {
            return false;
        }
        if (!has_adaptive_) {
            adaptive_ = candidate;
            has_adaptive_ = true;
        } else {
            const float alpha = static_cast<float>(ema_alpha_);
            for (size_t i = 0; i < adaptive_.data.size(); ++i) {
                adaptive_.data[i] += alpha * (candidate.data[i] - adaptive_.data[i]);
            }
        }
        last_update_frame_ = frame_index;
        stable_streak_ = 0;
        return true;
    }

    bool verify_recovery_candidate(const FeatureTensor& candidate, double* out_sim = nullptr) const {
        if (!has_anchor()) {
            if (out_sim) *out_sim = -1.0;
            return false;
        }
        const double sim = template_cosine_similarity(anchor_, candidate);
        if (out_sim) *out_sim = sim;
        return sim >= min_anchor_sim_;
    }

private:
    double ema_alpha_;
    int min_stable_streak_;
    int min_update_interval_;
    double min_anchor_sim_;
    double admit_anchor_sim_;

    FeatureTensor anchor_;
    FeatureTensor adaptive_;
    bool has_adaptive_ = false;
    int stable_streak_ = 0;
    int last_update_frame_ = -100000000;
    bool local_anchor_fallback_ = false;
};

}  // namespace lt

#pragma once

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

namespace lt {

struct RecoverySearchTile {
    double center_x = 0.0;
    double center_y = 0.0;
    int side = 0;
    int tile_count = 0;
};

struct PeakSeparationResult {
    double separation = 0.0;
    double alternative = 0.0;
    bool found_alt = false;
};

// Fixes the RV1106 sentinel bug where alternative=-1.0 inflated separation > 1.0.
// Supports independent row/col exclusion radii so wide/tall targets do not self-reject.
inline PeakSeparationResult compute_peak_separation(const float* score_map,
                                                    int rows, int cols,
                                                    int best_row, int best_col,
                                                    int exclude_radius_r = 2,
                                                    int exclude_radius_c = -1) {
    PeakSeparationResult res{};
    if (!score_map || rows <= 0 || cols <= 0) return res;
    const double best_score = score_map[best_row * cols + best_col];
    if (!std::isfinite(best_score)) return res;

    const int excl_r = std::max(0, exclude_radius_r);
    const int excl_c = (exclude_radius_c < 0) ? excl_r : std::max(0, exclude_radius_c);

    double best_alt = 0.0;
    bool found = false;
    for (int r = 0; r < rows; ++r) {
        const bool near_r = std::abs(r - best_row) <= excl_r;
        for (int c = 0; c < cols; ++c) {
            if (near_r && std::abs(c - best_col) <= excl_c) continue;
            const double val = score_map[r * cols + c];
            if (std::isfinite(val) && val >= 0.0) {
                if (!found || val > best_alt) {
                    best_alt = val;
                    found = true;
                }
            }
        }
    }
    res.alternative = found ? best_alt : 0.0;
    res.found_alt = found;
    res.separation = std::max(0.0, best_score - res.alternative);
    return res;
}

// Per-frame anti-inflation size clamp + aspect-ratio leash preserving geometric scale.
inline std::pair<double, double> clamp_box_aspect_and_step(double pred_w, double pred_h,
                                                           double cur_w, double cur_h,
                                                           double lr_eff,
                                                           double init_aspect) {
    const double cw = std::clamp(pred_w, cur_w * 0.80, cur_w * 1.25);
    const double ch = std::clamp(pred_h, cur_h * 0.80, cur_h * 1.25);
    double w = cw * lr_eff + (1.0 - lr_eff) * cur_w;
    double h = ch * lr_eff + (1.0 - lr_eff) * cur_h;
    if (init_aspect > 0.0 && w > 1.0 && h > 1.0) {
        const double min_ar = init_aspect * 0.65;
        const double max_ar = init_aspect * 1.55;
        const double cur_ar = w / h;
        if (cur_ar < min_ar || cur_ar > max_ar) {
            const double clamped_ar = std::clamp(cur_ar, min_ar, max_ar);
            const double area = w * h;
            w = std::sqrt(area * clamped_ar);
            h = std::sqrt(area / clamped_ar);
        }
    }
    return {w, h};
}

// Crisp high-confidence centered lock (low background floor) avoids false peak_separation_rejected
// against a single neighboring distractor, while covered lenses (high median floor) still reject.
inline double effective_peak_separation_threshold(double min_sep,
                                                  bool recovery_scan,
                                                  double best_cls,
                                                  bool peak_centered,
                                                  double bg_median) {
    if (!recovery_scan && best_cls >= 0.95 && peak_centered && bg_median < 0.20) {
        return std::min(min_sep, 0.03);
    }
    return min_sep;
}

inline bool scale_needs_confirmation(double w, double h, double prior_w, double prior_h,
                                     double ratio_limit = 1.20) {
    if (!std::isfinite(w) || !std::isfinite(h) || !std::isfinite(prior_w) || !std::isfinite(prior_h) ||
        w <= 0.0 || h <= 0.0 || prior_w <= 0.0 || prior_h <= 0.0 || ratio_limit <= 1.0) {
        return true;
    }
    return (w / prior_w > ratio_limit) || (prior_w / w > ratio_limit) ||
           (h / prior_h > ratio_limit) || (prior_h / h > ratio_limit);
}

inline bool same_recovery_candidate(double x, double y, double w, double h,
                                    double old_x, double old_y, double old_w, double old_h) {
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(w) || !std::isfinite(h) ||
        !std::isfinite(old_x) || !std::isfinite(old_y) || !std::isfinite(old_w) || !std::isfinite(old_h) ||
        w <= 0.0 || h <= 0.0 || old_w <= 0.0 || old_h <= 0.0) {
        return false;
    }
    const double dx = x - old_x;
    const double dy = y - old_y;
    const double tol = std::max(48.0, std::hypot(old_w, old_h) * 0.75);
    const double wr = w / old_w;
    const double hr = h / old_h;
    return (dx * dx + dy * dy <= tol * tol) && (wr >= 0.65 && wr <= 1.50) && (hr >= 0.65 && hr <= 1.50);
}

inline std::pair<int, int> recovery_spiral_cell(int columns, int rows,
                                                int origin_col, int origin_row,
                                                int sequence) {
    const int count = columns * rows;
    if (count <= 0) return {0, 0};
    const int seq = ((sequence % count) + count) % count;
    if (seq == 0) return {origin_col, origin_row};

    int accepted = 0;
    const int max_radius = std::max(columns, rows);
    for (int radius = 1; radius <= max_radius; ++radius) {
        for (int row = origin_row - radius + 1; row <= origin_row + radius; ++row) {
            const int col = origin_col + radius;
            if (col >= 0 && col < columns && row >= 0 && row < rows && ++accepted == seq) return {col, row};
        }
        for (int col = origin_col + radius - 1; col >= origin_col - radius; --col) {
            const int row = origin_row + radius;
            if (col >= 0 && col < columns && row >= 0 && row < rows && ++accepted == seq) return {col, row};
        }
        for (int row = origin_row + radius - 1; row >= origin_row - radius; --row) {
            const int col = origin_col - radius;
            if (col >= 0 && col < columns && row >= 0 && row < rows && ++accepted == seq) return {col, row};
        }
        for (int col = origin_col - radius + 1; col <= origin_col + radius; ++col) {
            const int row = origin_row - radius;
            if (col >= 0 && col < columns && row >= 0 && row < rows && ++accepted == seq) return {col, row};
        }
    }
    return {origin_col, origin_row};
}

inline RecoverySearchTile scale_aware_recovery_tile(int width, int height,
                                                    double obj_w, double obj_h,
                                                    int sequence,
                                                    int update_side = 256,
                                                    int exemplar_side = 128,
                                                    double origin_x = -1.0,
                                                    double origin_y = -1.0) {
    if (width < 2 || height < 2) return {};
    if (!std::isfinite(obj_w) || obj_w < 2.0) obj_w = 32.0;
    if (!std::isfinite(obj_h) || obj_h < 2.0) obj_h = 32.0;

    const double ctx = 0.5 * (obj_w + obj_h);
    const double tpl_side = std::sqrt((obj_w + ctx) * (obj_h + ctx));
    const double factors[3] = {1.0, 1.6, 0.7};

    struct Level { int side, cols, rows, count; };
    Level levels[3];
    int total = 0;
    for (int i = 0; i < 3; ++i) {
        const int req = static_cast<int>(std::llround(
            tpl_side * (static_cast<double>(update_side) / static_cast<double>(exemplar_side)) * factors[i]));
        const int side = std::min(std::max(width, height), std::max(96, (req + 1) & ~1));
        bool dup = false;
        for (int j = 0; j < i; ++j) {
            if (levels[j].side == side) { dup = true; break; }
        }
        const double step = side * 0.72;
        const int sx = std::max(0, width - side);
        const int sy = std::max(0, height - side);
        const int cols = (sx == 0) ? 1 : 1 + static_cast<int>(std::ceil(sx / step));
        const int rows = (sy == 0) ? 1 : 1 + static_cast<int>(std::ceil(sy / step));
        const int count = dup ? 0 : cols * rows;
        levels[i] = Level{side, cols, rows, count};
        total += count;
    }

    int tile = ((sequence % std::max(1, total)) + std::max(1, total)) % std::max(1, total);
    const double ox = (!std::isfinite(origin_x) || origin_x < 0.0) ? width * 0.5 : origin_x;
    const double oy = (!std::isfinite(origin_y) || origin_y < 0.0) ? height * 0.5 : origin_y;

    for (int i = 0; i < 3; ++i) {
        const auto& lv = levels[i];
        if (tile >= lv.count) {
            tile -= lv.count;
            continue;
        }
        const int ocol = (lv.cols == 1) ? 0 : static_cast<int>(std::llround(
            std::clamp((ox - lv.side * 0.5) / std::max(1.0, static_cast<double>(width - lv.side)), 0.0, 1.0) * (lv.cols - 1)));
        const int orow = (lv.rows == 1) ? 0 : static_cast<int>(std::llround(
            std::clamp((oy - lv.side * 0.5) / std::max(1.0, static_cast<double>(height - lv.side)), 0.0, 1.0) * (lv.rows - 1)));
        const auto [col, row] = recovery_spiral_cell(lv.cols, lv.rows, ocol, orow, tile);
        const double cx = (lv.cols == 1) ? width * 0.5 : lv.side * 0.5 + col * (width - lv.side) / static_cast<double>(lv.cols - 1);
        const double cy = (lv.rows == 1) ? height * 0.5 : lv.side * 0.5 + row * (height - lv.side) / static_cast<double>(lv.rows - 1);
        return RecoverySearchTile{cx, cy, lv.side, total};
    }
    return RecoverySearchTile{width * 0.5, height * 0.5, levels[0].side, total};
}

inline RecoverySearchTile recovery_anchor_tile(int width, int height,
                                               double obj_w, double obj_h,
                                               int update_side = 256,
                                               int exemplar_side = 128,
                                               double origin_x = 0.0,
                                               double origin_y = 0.0) {
    const auto base = scale_aware_recovery_tile(width, height, obj_w, obj_h, 0,
                                                update_side, exemplar_side, origin_x, origin_y);
    if (base.side <= 0) return base;
    return RecoverySearchTile{
        std::clamp(origin_x, 0.0, static_cast<double>(width - 1)),
        std::clamp(origin_y, 0.0, static_cast<double>(height - 1)),
        base.side,
        base.tile_count,
    };
}

inline RecoverySearchTile local_recovery_tile(int width, int height,
                                              double obj_w, double obj_h,
                                              int sequence,
                                              int update_side = 256,
                                              int exemplar_side = 128,
                                              double anchor_x = 0.0,
                                              double anchor_y = 0.0) {
    const auto base = recovery_anchor_tile(width, height, obj_w, obj_h,
                                           update_side, exemplar_side, anchor_x, anchor_y);
    if (base.side <= 0) return base;
    const auto [col, row] = recovery_spiral_cell(5, 5, 2, 2, sequence);
    const double step = base.side * 0.75;
    return RecoverySearchTile{
        std::clamp(anchor_x + (col - 2) * step, 0.0, static_cast<double>(width - 1)),
        std::clamp(anchor_y + (row - 2) * step, 0.0, static_cast<double>(height - 1)),
        base.side,
        25,
    };
}

inline bool recovery_anchor_revisit(int attempt) { return (attempt % 5) == 0; }

inline int recovery_template_index(int sequence, int tiles_per_sweep, int adapted_count) {
    if (tiles_per_sweep <= 0) return 0;
    return (sequence / tiles_per_sweep) % (adapted_count + 1);
}

}  // namespace lt

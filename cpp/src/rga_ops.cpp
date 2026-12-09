#include "rga_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#if defined(__linux__) && !defined(LT_DISABLE_RGA)
#include <im2d.h>
#include <rga.h>
#define LT_USE_RGA 1
#else
#define LT_USE_RGA 0
#endif

namespace lt {

namespace {

inline int python2round(double value) {
    return static_cast<int>(std::floor(value + 0.5));
}

inline uint8_t clamp_u8(int v) {
    return static_cast<uint8_t>(v < 0 ? 0 : (v > 255 ? 255 : v));
}

void bilinear_resize_bgr_cpu(const uint8_t* src, int sw, int sh, uint8_t* dst, int dw, int dh) {
    if (sw == dw && sh == dh) {
        std::memcpy(dst, src, static_cast<size_t>(dw) * dh * 3);
        return;
    }
    const double scale_x = static_cast<double>(sw) / static_cast<double>(dw);
    const double scale_y = static_cast<double>(sh) / static_cast<double>(dh);

    std::vector<int> x0_lut(dw), x1_lut(dw), fx_lut(dw);
    for (int x = 0; x < dw; ++x) {
        const double sx = (x + 0.5) * scale_x - 0.5;
        const int ix = static_cast<int>(std::floor(sx));
        const double frac = sx - ix;
        x0_lut[x] = std::clamp(ix, 0, sw - 1) * 3;
        x1_lut[x] = std::clamp(ix + 1, 0, sw - 1) * 3;
        fx_lut[x] = static_cast<int>(std::clamp(frac, 0.0, 1.0) * 256.0 + 0.5);
    }

    for (int y = 0; y < dh; ++y) {
        const double sy = (y + 0.5) * scale_y - 0.5;
        const int iy = static_cast<int>(std::floor(sy));
        const int y0 = std::clamp(iy, 0, sh - 1);
        const int y1 = std::clamp(iy + 1, 0, sh - 1);
        const int fy = static_cast<int>(std::clamp(sy - iy, 0.0, 1.0) * 256.0 + 0.5);
        const int iy0 = 256 - fy;

        const uint8_t* row0 = src + static_cast<size_t>(y0) * sw * 3;
        const uint8_t* row1 = src + static_cast<size_t>(y1) * sw * 3;
        uint8_t* out = dst + static_cast<size_t>(y) * dw * 3;

        for (int x = 0; x < dw; ++x) {
            const int o0 = x0_lut[x];
            const int o1 = x1_lut[x];
            const int fx = fx_lut[x];
            const int ix0 = 256 - fx;
            for (int c = 0; c < 3; ++c) {
                const int top = row0[o0 + c] * ix0 + row0[o1 + c] * fx;
                const int bot = row1[o0 + c] * ix0 + row1[o1 + c] * fx;
                out[x * 3 + c] = static_cast<uint8_t>((top * iy0 + bot * fy + 32768) >> 16);
            }
        }
    }
}

void nv12_to_bgr_cpu(const uint8_t* nv12, int w, int h, int ws, int hs, uint8_t* bgr) {
    const uint8_t* y_plane = nv12;
    const uint8_t* uv_plane = nv12 + static_cast<size_t>(ws) * hs;
    for (int y = 0; y < h; ++y) {
        const uint8_t* y_row = y_plane + static_cast<size_t>(y) * ws;
        const uint8_t* uv_row = uv_plane + static_cast<size_t>(y >> 1) * ws;
        uint8_t* out = bgr + static_cast<size_t>(y) * w * 3;
        for (int x = 0; x < w; ++x) {
            const int Y = y_row[x];
            const int U = uv_row[(x & ~1)] - 128;
            const int V = uv_row[(x & ~1) + 1] - 128;
            const int C = (Y - 16) * 298;
            out[x * 3 + 0] = clamp_u8((C + 516 * U + 128) >> 8);
            out[x * 3 + 1] = clamp_u8((C - 100 * U - 208 * V + 128) >> 8);
            out[x * 3 + 2] = clamp_u8((C + 409 * V + 128) >> 8);
        }
    }
}

void nv12_roi_to_packed_cpu(const uint8_t* nv12, int ws, int hs,
                            int src_x0, int src_y0, int copy_w, int copy_h,
                            int dst_x0, int dst_y0, int dst_stride_px,
                            bool want_rgb, uint8_t* dst) {
    const uint8_t* y_plane = nv12;
    const uint8_t* uv_plane = nv12 + static_cast<size_t>(ws) * hs;
    for (int r = 0; r < copy_h; ++r) {
        const int sy = src_y0 + r;
        const uint8_t* y_row = y_plane + static_cast<size_t>(sy) * ws;
        const uint8_t* uv_row = uv_plane + static_cast<size_t>(sy >> 1) * ws;
        uint8_t* out = dst + (static_cast<size_t>(dst_y0 + r) * dst_stride_px + dst_x0) * 3;
        for (int c = 0; c < copy_w; ++c) {
            const int sx = src_x0 + c;
            const int Y = y_row[sx];
            const int U = uv_row[(sx & ~1)] - 128;
            const int V = uv_row[(sx & ~1) + 1] - 128;
            const int C = (Y - 16) * 298;
            const uint8_t B = clamp_u8((C + 516 * U + 128) >> 8);
            const uint8_t G = clamp_u8((C - 100 * U - 208 * V + 128) >> 8);
            const uint8_t R = clamp_u8((C + 409 * V + 128) >> 8);
            if (want_rgb) {
                out[c * 3 + 0] = R;
                out[c * 3 + 1] = G;
                out[c * 3 + 2] = B;
            } else {
                out[c * 3 + 0] = B;
                out[c * 3 + 1] = G;
                out[c * 3 + 2] = R;
            }
        }
    }
}

void uyvy_to_bgr_cpu(const uint8_t* uyvy, int w, int h, uint8_t* bgr) {
    const size_t pairs = static_cast<size_t>(w) * h / 2;
    for (size_t i = 0; i < pairs; ++i) {
        const int U = uyvy[i * 4 + 0] - 128;
        const int Y0 = uyvy[i * 4 + 1];
        const int V = uyvy[i * 4 + 2] - 128;
        const int Y1 = uyvy[i * 4 + 3];
        const int C0 = (Y0 - 16) * 298;
        const int C1 = (Y1 - 16) * 298;
        bgr[i * 6 + 0] = clamp_u8((C0 + 516 * U + 128) >> 8);
        bgr[i * 6 + 1] = clamp_u8((C0 - 100 * U - 208 * V + 128) >> 8);
        bgr[i * 6 + 2] = clamp_u8((C0 + 409 * V + 128) >> 8);
        bgr[i * 6 + 3] = clamp_u8((C1 + 516 * U + 128) >> 8);
        bgr[i * 6 + 4] = clamp_u8((C1 - 100 * U - 208 * V + 128) >> 8);
        bgr[i * 6 + 5] = clamp_u8((C1 + 409 * V + 128) >> 8);
    }
}

}  // namespace

RgaOps::RgaOps() {
#if LT_USE_RGA
    const char* ver = querystring(RGA_VERSION);
    rga_ok_ = (ver != nullptr && ver[0] != '\0');
#else
    rga_ok_ = false;
#endif
}

bool RgaOps::nv12_to_bgr(const uint8_t* nv12, int w, int h, std::vector<uint8_t>& out_bgr,
                         int w_stride, int h_stride) {
    const int ws = (w_stride > 0) ? w_stride : w;
    const int hs = (h_stride > 0) ? h_stride : h;
    out_bgr.resize(static_cast<size_t>(w) * h * 3);
#if LT_USE_RGA
    if (rga_ok_ && (w % 4 == 0) && (h % 2 == 0) && (ws % 4 == 0) && (hs % 2 == 0)) {
        rga_buffer_t src = wrapbuffer_virtualaddr_t(const_cast<uint8_t*>(nv12), w, h, ws, hs, RK_FORMAT_YCbCr_420_SP);
        rga_buffer_t dst = wrapbuffer_virtualaddr_t(out_bgr.data(), w, h, w, h, RK_FORMAT_BGR_888);
        if (imcvtcolor(src, dst, RK_FORMAT_YCbCr_420_SP, RK_FORMAT_BGR_888, IM_YUV_TO_RGB_BT601_LIMIT) == IM_STATUS_SUCCESS) {
            return true;
        }
    }
#endif
    nv12_to_bgr_cpu(nv12, w, h, ws, hs, out_bgr.data());
    return true;
}

void RgaOps::bgr_to_nv12(const uint8_t* bgr, int w, int h, std::vector<uint8_t>& out_nv12) {
    out_nv12.resize(static_cast<size_t>(w) * h * 3 / 2);
    uint8_t* y_plane = out_nv12.data();
    uint8_t* uv_plane = out_nv12.data() + static_cast<size_t>(w) * h;
    for (int y = 0; y < h; ++y) {
        const uint8_t* row = bgr + static_cast<size_t>(y) * w * 3;
        uint8_t* y_row = y_plane + static_cast<size_t>(y) * w;
        for (int x = 0; x < w; ++x) {
            const int B = row[x * 3 + 0];
            const int G = row[x * 3 + 1];
            const int R = row[x * 3 + 2];
            y_row[x] = clamp_u8(((66 * R + 129 * G + 25 * B + 128) >> 8) + 16);
        }
    }
    for (int y = 0; y < h; y += 2) {
        const uint8_t* row0 = bgr + static_cast<size_t>(y) * w * 3;
        const uint8_t* row1 = bgr + static_cast<size_t>(std::min(y + 1, h - 1)) * w * 3;
        uint8_t* uv_row = uv_plane + static_cast<size_t>(y >> 1) * w;
        for (int x = 0; x < w; x += 2) {
            const int x1 = std::min(x + 1, w - 1);
            const int B = (row0[x * 3 + 0] + row0[x1 * 3 + 0] + row1[x * 3 + 0] + row1[x1 * 3 + 0] + 2) >> 2;
            const int G = (row0[x * 3 + 1] + row0[x1 * 3 + 1] + row1[x * 3 + 1] + row1[x1 * 3 + 1] + 2) >> 2;
            const int R = (row0[x * 3 + 2] + row0[x1 * 3 + 2] + row1[x * 3 + 2] + row1[x1 * 3 + 2] + 2) >> 2;
            uv_row[x + 0] = clamp_u8(((-38 * R - 74 * G + 112 * B + 128) >> 8) + 128);
            uv_row[x + 1] = clamp_u8(((112 * R - 94 * G - 18 * B + 128) >> 8) + 128);
        }
    }
}

bool RgaOps::uyvy_to_bgr(const uint8_t* uyvy, int w, int h, std::vector<uint8_t>& out_bgr) {
    out_bgr.resize(static_cast<size_t>(w) * h * 3);
#if LT_USE_RGA
    if (rga_ok_ && (w % 4 == 0) && (h % 2 == 0)) {
        rga_buffer_t src = wrapbuffer_virtualaddr(const_cast<uint8_t*>(uyvy), w, h, RK_FORMAT_UYVY_422);
        rga_buffer_t dst = wrapbuffer_virtualaddr(out_bgr.data(), w, h, RK_FORMAT_BGR_888);
        if (imcvtcolor(src, dst, RK_FORMAT_UYVY_422, RK_FORMAT_BGR_888, IM_YUV_TO_RGB_BT601_LIMIT) == IM_STATUS_SUCCESS) {
            return true;
        }
    }
#endif
    uyvy_to_bgr_cpu(uyvy, w, h, out_bgr.data());
    return true;
}

bool RgaOps::resize_bgr(const uint8_t* src, int sw, int sh, uint8_t* dst, int dw, int dh) {
    if (sw == dw && sh == dh) {
        std::memcpy(dst, src, static_cast<size_t>(dw) * dh * 3);
        return true;
    }
#if LT_USE_RGA
    // RGA2 requires even dims and 4-pixel aligned widths; avoid extreme scale factors.
    if (rga_ok_ && sw >= 16 && sh >= 16 && dw >= 16 && dh >= 16 &&
        (sw % 4 == 0) && (sh % 2 == 0) && (dw % 4 == 0) && (dh % 2 == 0)) {
        rga_buffer_t sbuf = wrapbuffer_virtualaddr(const_cast<uint8_t*>(src), sw, sh, RK_FORMAT_BGR_888);
        rga_buffer_t dbuf = wrapbuffer_virtualaddr(dst, dw, dh, RK_FORMAT_BGR_888);
        if (imresize(sbuf, dbuf) == IM_STATUS_SUCCESS) {
            return true;
        }
    }
#endif
    bilinear_resize_bgr_cpu(src, sw, sh, dst, dw, dh);
    return true;
}

void RgaOps::get_subwindow_bgr(const uint8_t* bgr, int im_w, int im_h,
                               double cx, double cy, int model_sz, int original_sz,
                               const std::array<float, 3>& avg_chans,
                               std::vector<uint8_t>& out_patch,
                               CropInfo* out_info) {
    const int sz = std::max(1, original_sz);
    const double half = (sz + 1) * 0.5;
    const int c_xmin = python2round(cx - half);
    const int c_xmax = c_xmin + sz - 1;
    const int c_ymin = python2round(cy - half);
    const int c_ymax = c_ymin + sz - 1;

    if (out_info) {
        *out_info = CropInfo{c_xmin, c_xmax, c_ymin, c_ymax};
    }

    const int src_x0 = std::max(0, c_xmin);
    const int src_x1 = std::min(im_w, c_xmax + 1);
    const int src_y0 = std::max(0, c_ymin);
    const int src_y1 = std::min(im_h, c_ymax + 1);

    const uint8_t fill_b = clamp_u8(static_cast<int>(std::lround(avg_chans[0])));
    const uint8_t fill_g = clamp_u8(static_cast<int>(std::lround(avg_chans[1])));
    const uint8_t fill_r = clamp_u8(static_cast<int>(std::lround(avg_chans[2])));

    scratch_roi_.resize(static_cast<size_t>(sz) * sz * 3);
    const bool needs_pad = (c_xmin < 0 || c_ymin < 0 || c_xmax >= im_w || c_ymax >= im_h);
    if (needs_pad) {
        uint8_t* p = scratch_roi_.data();
        const size_t n = static_cast<size_t>(sz) * sz;
        for (size_t i = 0; i < n; ++i) {
            p[i * 3 + 0] = fill_b;
            p[i * 3 + 1] = fill_g;
            p[i * 3 + 2] = fill_r;
        }
    }

    if (src_x1 > src_x0 && src_y1 > src_y0) {
        const int copy_w = src_x1 - src_x0;
        const int copy_h = src_y1 - src_y0;
        const int dst_x0 = src_x0 - c_xmin;
        const int dst_y0 = src_y0 - c_ymin;
        const size_t row_bytes = static_cast<size_t>(copy_w) * 3;
        for (int r = 0; r < copy_h; ++r) {
            const uint8_t* srow = bgr + (static_cast<size_t>(src_y0 + r) * im_w + src_x0) * 3;
            uint8_t* drow = scratch_roi_.data() + (static_cast<size_t>(dst_y0 + r) * sz + dst_x0) * 3;
            std::memcpy(drow, srow, row_bytes);
        }
    }

    out_patch.resize(static_cast<size_t>(model_sz) * model_sz * 3);
    resize_bgr(scratch_roi_.data(), sz, sz, out_patch.data(), model_sz, model_sz);
}

void RgaOps::get_subwindow_nv12(const uint8_t* nv12, int im_w, int im_h,
                                double cx, double cy, int model_sz, int original_sz,
                                const std::array<float, 3>& avg_chans_bgr,
                                bool want_rgb,
                                std::vector<uint8_t>& out_patch,
                                int w_stride, int h_stride,
                                CropInfo* out_info) {
    const int ws = (w_stride > 0) ? w_stride : im_w;
    const int hs = (h_stride > 0) ? h_stride : im_h;
    const int sz = std::max(1, original_sz);
    const double half = (sz + 1) * 0.5;
    const int c_xmin = python2round(cx - half);
    const int c_xmax = c_xmin + sz - 1;
    const int c_ymin = python2round(cy - half);
    const int c_ymax = c_ymin + sz - 1;

    if (out_info) {
        *out_info = CropInfo{c_xmin, c_xmax, c_ymin, c_ymax};
    }

    const int src_x0 = std::max(0, c_xmin);
    const int src_x1 = std::min(im_w, c_xmax + 1);
    const int src_y0 = std::max(0, c_ymin);
    const int src_y1 = std::min(im_h, c_ymax + 1);

    const uint8_t fill_b = clamp_u8(static_cast<int>(std::lround(avg_chans_bgr[0])));
    const uint8_t fill_g = clamp_u8(static_cast<int>(std::lround(avg_chans_bgr[1])));
    const uint8_t fill_r = clamp_u8(static_cast<int>(std::lround(avg_chans_bgr[2])));
    const uint8_t c0 = want_rgb ? fill_r : fill_b;
    const uint8_t c1 = fill_g;
    const uint8_t c2 = want_rgb ? fill_b : fill_r;

    out_patch.resize(static_cast<size_t>(model_sz) * model_sz * 3);

    auto fill_buf = [&](uint8_t* p, size_t n_px) {
        for (size_t i = 0; i < n_px; ++i) {
            p[i * 3 + 0] = c0;
            p[i * 3 + 1] = c1;
            p[i * 3 + 2] = c2;
        }
    };

    if (src_x1 <= src_x0 || src_y1 <= src_y0) {
        fill_buf(out_patch.data(), static_cast<size_t>(model_sz) * model_sz);
        return;
    }

    const bool needs_pad = (c_xmin < 0 || c_ymin < 0 || c_xmax >= im_w || c_ymax >= im_h);

#if LT_USE_RGA
    // Single-pass RGA2 hardware crop + NV12->RGB/BGR + bilinear resize (zero full-frame BGR conversion).
    if (rga_ok_ && (ws % 4 == 0) && (hs % 2 == 0) && (im_w % 2 == 0) && (im_h % 2 == 0) &&
        (model_sz >= 16) && (model_sz % 4 == 0) && (model_sz % 2 == 0)) {
        const int sx0 = src_x0 & ~1;
        const int sy0 = src_y0 & ~1;
        const int sx1 = std::min(im_w, (src_x1 + 1) & ~1);
        const int sy1 = std::min(im_h, (src_y1 + 1) & ~1);
        const int sw = (sx1 - sx0) & ~1;
        const int sh = (sy1 - sy0) & ~1;

        im_rect srect{sx0, sy0, sw, sh};
        im_rect drect{0, 0, model_sz, model_sz};
        if (needs_pad) {
            const double scale = static_cast<double>(model_sz) / static_cast<double>(sz);
            const int dx0 = std::clamp(static_cast<int>(std::lround((sx0 - c_xmin) * scale)) & ~1, 0, model_sz - 2);
            const int dy0 = std::clamp(static_cast<int>(std::lround((sy0 - c_ymin) * scale)) & ~1, 0, model_sz - 2);
            const int dw = std::min(model_sz - dx0, std::max(2, static_cast<int>(std::lround(sw * scale)) & ~1));
            const int dh = std::min(model_sz - dy0, std::max(2, static_cast<int>(std::lround(sh * scale)) & ~1));
            drect = im_rect{dx0, dy0, dw, dh};
        }

        const bool rga_valid =
            (srect.width >= 16 && srect.height >= 16 && drect.width >= 16 && drect.height >= 16 &&
             srect.width <= drect.width * 16 && drect.width <= srect.width * 16 &&
             srect.height <= drect.height * 16 && drect.height <= srect.height * 16);
        if (rga_valid) {
            if (needs_pad) {
                fill_buf(out_patch.data(), static_cast<size_t>(model_sz) * model_sz);
            }
            rga_buffer_t src = wrapbuffer_virtualaddr_t(
                const_cast<uint8_t*>(nv12), im_w, im_h, ws, hs, RK_FORMAT_YCbCr_420_SP);
            src.color_space_mode = IM_YUV_TO_RGB_BT601_LIMIT;
            const int dst_fmt = want_rgb ? RK_FORMAT_RGB_888 : RK_FORMAT_BGR_888;
            rga_buffer_t dst = wrapbuffer_virtualaddr_t(
                out_patch.data(), model_sz, model_sz, model_sz, model_sz, dst_fmt);
            rga_buffer_t empty_pat{};
            im_rect empty_rect{};
            if (improcess(src, dst, empty_pat, srect, drect, empty_rect, IM_SYNC) == IM_STATUS_SUCCESS) {
                return;
            }
        }
    }
#endif

    // ROI-only CPU fallback (used for odd 127x127 Init crop or non-RGA hosts; never touches full frame).
    scratch_roi_.resize(static_cast<size_t>(sz) * sz * 3);
    if (needs_pad) {
        fill_buf(scratch_roi_.data(), static_cast<size_t>(sz) * sz);
    }
    nv12_roi_to_packed_cpu(nv12, ws, hs, src_x0, src_y0, src_x1 - src_x0, src_y1 - src_y0,
                           src_x0 - c_xmin, src_y0 - c_ymin, sz, want_rgb, scratch_roi_.data());
    resize_bgr(scratch_roi_.data(), sz, sz, out_patch.data(), model_sz, model_sz);
}

std::array<float, 3> RgaOps::compute_mean_bgr(const uint8_t* bgr, int w, int h) {
    // Subsample every 4th pixel for ~0.05 ms mean estimation on 720p.
    double s0 = 0.0, s1 = 0.0, s2 = 0.0;
    size_t count = 0;
    for (int y = 0; y < h; y += 4) {
        const uint8_t* row = bgr + static_cast<size_t>(y) * w * 3;
        for (int x = 0; x < w; x += 4) {
            s0 += row[x * 3 + 0];
            s1 += row[x * 3 + 1];
            s2 += row[x * 3 + 2];
            ++count;
        }
    }
    if (count == 0) return {128.0f, 128.0f, 128.0f};
    return {
        static_cast<float>(s0 / count),
        static_cast<float>(s1 / count),
        static_cast<float>(s2 / count),
    };
}

std::array<float, 3> RgaOps::compute_mean_nv12(const uint8_t* nv12, int w, int h,
                                               int w_stride, int h_stride) {
    const int ws = (w_stride > 0) ? w_stride : w;
    const int hs = (h_stride > 0) ? h_stride : h;
    const uint8_t* y_plane = nv12;
    const uint8_t* uv_plane = nv12 + static_cast<size_t>(ws) * hs;
    double sb = 0.0, sg = 0.0, sr = 0.0;
    size_t count = 0;
    for (int y = 0; y < h; y += 4) {
        const uint8_t* y_row = y_plane + static_cast<size_t>(y) * ws;
        const uint8_t* uv_row = uv_plane + static_cast<size_t>(y >> 1) * ws;
        for (int x = 0; x < w; x += 4) {
            const int Y = y_row[x];
            const int U = uv_row[(x & ~1)] - 128;
            const int V = uv_row[(x & ~1) + 1] - 128;
            const int C = (Y - 16) * 298;
            sb += clamp_u8((C + 516 * U + 128) >> 8);
            sg += clamp_u8((C - 100 * U - 208 * V + 128) >> 8);
            sr += clamp_u8((C + 409 * V + 128) >> 8);
            ++count;
        }
    }
    if (count == 0) return {128.0f, 128.0f, 128.0f};
    return {
        static_cast<float>(sb / count),
        static_cast<float>(sg / count),
        static_cast<float>(sr / count),
    };
}

void RgaOps::draw_box_bgr(uint8_t* bgr, int w, int h,
                          double cx, double cy, double bw, double bh,
                          uint8_t b, uint8_t g, uint8_t r,
                          int thickness, int fixed_visual_size) {
    if (!bgr || w <= 0 || h <= 0) return;

    // Visual box dimensions: optionally fixed square, else true target size with minimum visibility floor
    // and outward padding so corner brackets frame the target from the outside without covering edges.
    constexpr int kOutwardPad = 4;
    constexpr double kMinVisualSide = 28.0;
    const double vis_w = (fixed_visual_size > 0) ? static_cast<double>(fixed_visual_size)
                                                 : std::max(bw, kMinVisualSide) + 2.0 * kOutwardPad;
    const double vis_h = (fixed_visual_size > 0) ? static_cast<double>(fixed_visual_size)
                                                 : std::max(bh, kMinVisualSide) + 2.0 * kOutwardPad;

    const int icx = static_cast<int>(std::lround(cx));
    const int icy = static_cast<int>(std::lround(cy));
    const int x0 = static_cast<int>(std::lround(cx - vis_w * 0.5));
    const int y0 = static_cast<int>(std::lround(cy - vis_h * 0.5));
    const int x1 = static_cast<int>(std::lround(cx + vis_w * 0.5));
    const int y1 = static_cast<int>(std::lround(cy + vis_h * 0.5));
    if (x1 <= x0 || y1 <= y0) return;

    const int t = std::max(1, thickness);
    const int arm = std::clamp(static_cast<int>(std::lround(std::min(vis_w, vis_h) * 0.26)), 10, 28);

    auto fill_rect_color = [&](int rx0, int ry0, int rx1, int ry1, uint8_t cb, uint8_t cg, uint8_t cr) {
        if (rx1 < 0 || ry1 < 0 || rx0 >= w || ry0 >= h) return;
        rx0 = std::clamp(rx0, 0, w - 1);
        rx1 = std::clamp(rx1, 0, w - 1);
        ry0 = std::clamp(ry0, 0, h - 1);
        ry1 = std::clamp(ry1, 0, h - 1);
        for (int y = ry0; y <= ry1; ++y) {
            uint8_t* row = bgr + static_cast<size_t>(y) * w * 3;
            for (int x = rx0; x <= rx1; ++x) {
                row[x * 3 + 0] = cb;
                row[x * 3 + 1] = cg;
                row[x * 3 + 2] = cr;
            }
        }
    };

    // Draw dark outline first, then bright foreground so reticle stays readable on bright sky & dark ground.
    auto draw_bar = [&](int rx0, int ry0, int rx1, int ry1, bool outline) {
        if (outline) {
            fill_rect_color(rx0 - 1, ry0 - 1, rx1 + 1, ry1 + 1, 12, 12, 12);
        } else {
            fill_rect_color(rx0, ry0, rx1, ry1, b, g, r);
        }
    };

    const int cross_gap = 4;
    const int cross_len = 10;
    const int ct = std::max(1, t - (t > 2 ? 1 : 0));  // crisp center crosshair stroke
    const int ch0 = ct / 2;
    const int ch1 = ct - 1 - ch0;

    for (int pass = 0; pass < 2; ++pass) {
        const bool outline = (pass == 0);

        // 1. Four outer L-shaped corner brackets (outside target boundary)
        // Top-left
        draw_bar(x0, y0, x0 + arm - 1, y0 + t - 1, outline);
        draw_bar(x0, y0, x0 + t - 1, y0 + arm - 1, outline);
        // Top-right
        draw_bar(x1 - arm + 1, y0, x1, y0 + t - 1, outline);
        draw_bar(x1 - t + 1, y0, x1, y0 + arm - 1, outline);
        // Bottom-left
        draw_bar(x0, y1 - t + 1, x0 + arm - 1, y1, outline);
        draw_bar(x0, y1 - arm + 1, x0 + t - 1, y1, outline);
        // Bottom-right
        draw_bar(x1 - arm + 1, y1 - t + 1, x1, y1, outline);
        draw_bar(x1 - t + 1, y1 - arm + 1, x1, y1, outline);

        // 2. Center crosshair with open center gap (never occludes small targets)
        draw_bar(icx - cross_gap - cross_len, icy - ch0, icx - cross_gap, icy + ch1, outline);  // left
        draw_bar(icx + cross_gap, icy - ch0, icx + cross_gap + cross_len, icy + ch1, outline);  // right
        draw_bar(icx - ch0, icy - cross_gap - cross_len, icx + ch1, icy - cross_gap, outline);  // top
        draw_bar(icx - ch0, icy + cross_gap, icx + ch1, icy + cross_gap + cross_len, outline);  // bottom
    }
}

}  // namespace lt

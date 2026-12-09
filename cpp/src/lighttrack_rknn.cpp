#include "lighttrack_rknn.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <rknn_api.h>

namespace lt {

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

bool read_file_bytes(const std::string& path, std::vector<uint8_t>& out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    const auto sz = f.tellg();
    if (sz <= 0) return false;
    out.resize(static_cast<size_t>(sz));
    f.seekg(0, std::ios::beg);
    return static_cast<bool>(f.read(reinterpret_cast<char*>(out.data()), sz));
}

inline double sz_wh(double w, double h) {
    const double pad = (w + h) * 0.5;
    return std::sqrt(std::max((w + pad) * (h + pad), 0.0));
}

inline double change_ratio(double r) {
    const double safe = std::max(r, 1e-6);
    return std::max(safe, 1.0 / safe);
}

inline float sigmoid_f(float x) {
    const double c = std::clamp(static_cast<double>(x), -60.0, 60.0);
    return static_cast<float>(1.0 / (1.0 + std::exp(-c)));
}

int spatial_side_from_attr(const rknn_tensor_attr& attr, int fallback) {
    // NHWC: [1, H, W, 3] -> dims[1]; NCHW: [1, 3, H, W] -> dims[2]
    if (attr.n_dims == 4) {
        if (attr.fmt == RKNN_TENSOR_NHWC || attr.dims[3] == 3) return static_cast<int>(attr.dims[1]);
        if (attr.dims[1] == 3) return static_cast<int>(attr.dims[2]);
    }
    return fallback;
}

void dump_tensor_attr(const char* tag, const rknn_tensor_attr& a) {
    std::fprintf(stderr, "[RKNN] %s idx=%u name=%s dims=[", tag, a.index, a.name);
    for (uint32_t i = 0; i < a.n_dims; ++i) {
        std::fprintf(stderr, "%u%s", a.dims[i], (i + 1 < a.n_dims) ? "," : "");
    }
    std::fprintf(stderr, "] fmt=%d type=%d qnt=%d zp=%d scale=%.6f n_elems=%u\n",
                 static_cast<int>(a.fmt), static_cast<int>(a.type),
                 static_cast<int>(a.qnt_type), a.zp, a.scale, a.n_elems);
}

}  // namespace

struct LightTrackRknn::Impl {
    rknn_context z_ctx = 0;
    rknn_context x_ctx = 0;
    rknn_input_output_num z_io{};
    rknn_input_output_num x_io{};
    std::vector<rknn_tensor_attr> z_in_attrs;
    std::vector<rknn_tensor_attr> z_out_attrs;
    std::vector<rknn_tensor_attr> x_in_attrs;
    std::vector<rknn_tensor_attr> x_out_attrs;

    int x_tpl_input_idx = 0;
    int x_img_input_idx = 1;
    int x_cls_output_idx = 0;
    int x_bbox_output_idx = 1;
    bool z_out_needs_nhwc_transpose = false;
    bool x_img_is_u8 = true;
    bool z_img_is_u8 = true;

    // Zero-copy IO memory buffers (rknn_create_mem + rknn_set_io_mem)
    bool zero_copy_active = false;
    rknn_tensor_mem* z_in_mem = nullptr;
    rknn_tensor_mem* z_out_mem = nullptr;
    rknn_tensor_mem* x_tpl_mem = nullptr;
    rknn_tensor_mem* x_img_mem = nullptr;
    rknn_tensor_mem* x_out_mems[2] = {nullptr, nullptr};
    rknn_tensor_attr z_in_io_attr{};
    rknn_tensor_attr z_out_io_attr{};
    rknn_tensor_attr x_tpl_io_attr{};
    rknn_tensor_attr x_img_io_attr{};
    rknn_tensor_attr x_out_io_attrs[2]{};
    const float* last_uploaded_tpl_ptr = nullptr;
    uint64_t tpl_upload_gen = 0;
    uint64_t last_uploaded_gen = 0;

    std::vector<float> f32_z_scratch;
    std::vector<float> f32_x_scratch;

    void destroy_zero_copy_mems() {
        if (z_ctx) {
            if (z_in_mem) { rknn_destroy_mem(z_ctx, z_in_mem); z_in_mem = nullptr; }
            if (z_out_mem) { rknn_destroy_mem(z_ctx, z_out_mem); z_out_mem = nullptr; }
        }
        if (x_ctx) {
            if (x_tpl_mem) { rknn_destroy_mem(x_ctx, x_tpl_mem); x_tpl_mem = nullptr; }
            if (x_img_mem) { rknn_destroy_mem(x_ctx, x_img_mem); x_img_mem = nullptr; }
            for (int i = 0; i < 2; ++i) {
                if (x_out_mems[i]) { rknn_destroy_mem(x_ctx, x_out_mems[i]); x_out_mems[i] = nullptr; }
            }
        }
        zero_copy_active = false;
        last_uploaded_tpl_ptr = nullptr;
        last_uploaded_gen = 0;
    }
};

static void copy_u8_image_with_stride(const uint8_t* src, int height, int width, int channels,
                                      uint8_t* dst, int w_stride) {
    if (w_stride <= 0 || w_stride == width) {
        std::memcpy(dst, src, static_cast<size_t>(height) * width * channels);
        return;
    }
    const size_t src_row = static_cast<size_t>(width) * channels;
    const size_t dst_row = static_cast<size_t>(w_stride) * channels;
    for (int h = 0; h < height; ++h) {
        std::memcpy(dst + h * dst_row, src + h * src_row, src_row);
    }
}

bool LightTrackRknn::is_zero_copy() const {
    return impl_ && impl_->zero_copy_active;
}

LightTrackRknn::LightTrackRknn(RgaOps& rga, const TrackerPolicy& policy)
    : impl_(new Impl()),
      rga_(rga),
      policy_(policy),
      template_memory_(policy.template_ema_alpha,
                       policy.template_stable_streak,
                       policy.template_update_interval,
                       policy.recovery_min_anchor_similarity) {}

LightTrackRknn::~LightTrackRknn() {
    release();
    delete impl_;
    impl_ = nullptr;
}

void LightTrackRknn::release() {
    if (!impl_) return;
    impl_->destroy_zero_copy_mems();
    if (impl_->z_ctx) {
        rknn_destroy(impl_->z_ctx);
        impl_->z_ctx = 0;
    }
    if (impl_->x_ctx) {
        rknn_destroy(impl_->x_ctx);
        impl_->x_ctx = 0;
    }
    loaded_ = false;
}

void LightTrackRknn::reset_state() {
    status_ = TrackerStatus::IDLE;
    frame_counter_ = 0;
    low_conf_streak_ = 0;
    last_ts_ = -1.0;
    lost_since_ = -1.0;
    recovery_attempt_ = 0;
    recovery_tile_index_ = 0;
    has_recovery_anchor_ = false;
    clear_pending();
}

void LightTrackRknn::clear_pending() {
    pending_valid_ = false;
    pending_hits_ = 0;
    pending_tpl_idx_ = 0;
    pending_recovery_side_ = 0;
}

bool LightTrackRknn::load_models(const std::string& z_model_path,
                                 const std::string& x_model_path,
                                 int z_core_mask,
                                 int x_core_mask) {
    release();
    std::vector<uint8_t> z_bytes, x_bytes;
    if (!read_file_bytes(z_model_path, z_bytes)) {
        std::fprintf(stderr, "[RKNN] Failed to read z model: %s\n", z_model_path.c_str());
        return false;
    }
    if (!read_file_bytes(x_model_path, x_bytes)) {
        std::fprintf(stderr, "[RKNN] Failed to read x model: %s\n", x_model_path.c_str());
        return false;
    }

    int ret = rknn_init(&impl_->z_ctx, z_bytes.data(), static_cast<uint32_t>(z_bytes.size()), 0, nullptr);
    if (ret < 0) {
        std::fprintf(stderr, "[RKNN] rknn_init(z) failed: %d\n", ret);
        release();
        return false;
    }
    ret = rknn_init(&impl_->x_ctx, x_bytes.data(), static_cast<uint32_t>(x_bytes.size()), 0, nullptr);
    if (ret < 0) {
        std::fprintf(stderr, "[RKNN] rknn_init(x) failed: %d\n", ret);
        release();
        return false;
    }

    rknn_set_core_mask(impl_->z_ctx, static_cast<rknn_core_mask>(z_core_mask));
    rknn_set_core_mask(impl_->x_ctx, static_cast<rknn_core_mask>(x_core_mask));

    if (rknn_query(impl_->z_ctx, RKNN_QUERY_IN_OUT_NUM, &impl_->z_io, sizeof(impl_->z_io)) < 0 ||
        rknn_query(impl_->x_ctx, RKNN_QUERY_IN_OUT_NUM, &impl_->x_io, sizeof(impl_->x_io)) < 0) {
        std::fprintf(stderr, "[RKNN] Failed to query IO counts\n");
        release();
        return false;
    }
    if (impl_->z_io.n_input < 1 || impl_->z_io.n_output < 1 ||
        impl_->x_io.n_input < 2 || impl_->x_io.n_output < 2) {
        std::fprintf(stderr, "[RKNN] Unexpected IO counts: z=(%u,%u) x=(%u,%u)\n",
                     impl_->z_io.n_input, impl_->z_io.n_output,
                     impl_->x_io.n_input, impl_->x_io.n_output);
        release();
        return false;
    }

    auto query_attrs = [](rknn_context ctx, rknn_query_cmd cmd, uint32_t n, std::vector<rknn_tensor_attr>& out) {
        out.resize(n);
        for (uint32_t i = 0; i < n; ++i) {
            std::memset(&out[i], 0, sizeof(rknn_tensor_attr));
            out[i].index = i;
            if (rknn_query(ctx, cmd, &out[i], sizeof(rknn_tensor_attr)) < 0) return false;
        }
        return true;
    };

    if (!query_attrs(impl_->z_ctx, RKNN_QUERY_INPUT_ATTR, impl_->z_io.n_input, impl_->z_in_attrs) ||
        !query_attrs(impl_->z_ctx, RKNN_QUERY_OUTPUT_ATTR, impl_->z_io.n_output, impl_->z_out_attrs) ||
        !query_attrs(impl_->x_ctx, RKNN_QUERY_INPUT_ATTR, impl_->x_io.n_input, impl_->x_in_attrs) ||
        !query_attrs(impl_->x_ctx, RKNN_QUERY_OUTPUT_ATTR, impl_->x_io.n_output, impl_->x_out_attrs)) {
        std::fprintf(stderr, "[RKNN] Failed to query tensor attributes\n");
        release();
        return false;
    }

    dump_tensor_attr("z.in[0]", impl_->z_in_attrs[0]);
    dump_tensor_attr("z.out[0]", impl_->z_out_attrs[0]);
    dump_tensor_attr("x.in[0]", impl_->x_in_attrs[0]);
    dump_tensor_attr("x.in[1]", impl_->x_in_attrs[1]);
    dump_tensor_attr("x.out[0]", impl_->x_out_attrs[0]);
    dump_tensor_attr("x.out[1]", impl_->x_out_attrs[1]);

    // Determine which x_model input is the RGB/BGR image vs template feature tensor.
    const auto is_image_tensor = [](const rknn_tensor_attr& a) {
        return a.n_dims == 4 && (a.dims[3] == 3 || a.dims[1] == 3) &&
               (a.dims[1] >= 127 || a.dims[2] >= 127);
    };
    if (is_image_tensor(impl_->x_in_attrs[0]) && !is_image_tensor(impl_->x_in_attrs[1])) {
        impl_->x_img_input_idx = 0;
        impl_->x_tpl_input_idx = 1;
    } else {
        impl_->x_tpl_input_idx = 0;
        impl_->x_img_input_idx = 1;
    }

    // Determine which x_model output is cls (1 channel) vs bbox (4 channels).
    if (impl_->x_out_attrs[0].n_elems > impl_->x_out_attrs[1].n_elems) {
        impl_->x_bbox_output_idx = 0;
        impl_->x_cls_output_idx = 1;
    } else {
        impl_->x_cls_output_idx = 0;
        impl_->x_bbox_output_idx = 1;
    }

    exemplar_size_ = spatial_side_from_attr(impl_->z_in_attrs[0], 128);
    instance_size_ = spatial_side_from_attr(impl_->x_in_attrs[impl_->x_img_input_idx], 256);

    // Infer score_size directly from cls output tensor (e.g., 16x16=256 or 14x14=196).
    const auto& cls_attr = impl_->x_out_attrs[impl_->x_cls_output_idx];
    const int inferred_score = static_cast<int>(std::llround(std::sqrt(static_cast<double>(cls_attr.n_elems))));
    score_size_ = (inferred_score * inferred_score == static_cast<int>(cls_attr.n_elems))
                      ? inferred_score
                      : static_cast<int>(std::llround(static_cast<double>(instance_size_) / total_stride_));
    total_stride_ = std::max(1, static_cast<int>(std::llround(static_cast<double>(instance_size_) / score_size_)));

    // Check if z_out is NCHW while x_in[tpl] expects NHWC (matches LightTrack ONNX->RKNN export).
    const auto& zout = impl_->z_out_attrs[0];
    const auto& xtpl = impl_->x_in_attrs[impl_->x_tpl_input_idx];
    impl_->z_out_needs_nhwc_transpose =
        (zout.n_dims == 4 && xtpl.n_dims == 4 &&
         zout.dims[1] == xtpl.dims[3] && zout.dims[2] == xtpl.dims[1] && zout.dims[3] == xtpl.dims[2] &&
         zout.dims[1] != zout.dims[3]);

    // Always feed image inputs as UINT8 NHWC (pass_through=0) so librknnrt applies
    // the baked mean_values/std_values normalization for both FP16 and INT8 models.
    impl_->z_img_is_u8 = true;
    impl_->x_img_is_u8 = true;

    // Initialize official Rockchip Zero-Copy IO memory (rknn_create_mem + rknn_set_io_mem).
    if (policy_.zero_copy_enabled) {
        bool ok_zc = true;
        impl_->z_in_io_attr = impl_->z_in_attrs[0];
        impl_->z_in_io_attr.type = RKNN_TENSOR_UINT8;
        impl_->z_in_io_attr.fmt = RKNN_TENSOR_NHWC;
        const uint32_t z_in_bytes = std::max<uint32_t>(
            impl_->z_in_io_attr.size_with_stride,
            static_cast<uint32_t>(exemplar_size_ * exemplar_size_ * 3));
        impl_->z_in_mem = rknn_create_mem(impl_->z_ctx, z_in_bytes);

        impl_->z_out_io_attr = impl_->z_out_attrs[0];
        impl_->z_out_io_attr.type = RKNN_TENSOR_FLOAT32;
        const uint32_t z_out_bytes = std::max<uint32_t>(
            impl_->z_out_io_attr.size_with_stride,
            impl_->z_out_io_attr.n_elems * static_cast<uint32_t>(sizeof(float)));
        impl_->z_out_mem = rknn_create_mem(impl_->z_ctx, z_out_bytes);

        const int ti = impl_->x_tpl_input_idx;
        const int ii = impl_->x_img_input_idx;
        impl_->x_tpl_io_attr = impl_->x_in_attrs[ti];
        impl_->x_tpl_io_attr.type = RKNN_TENSOR_FLOAT32;
        impl_->x_tpl_io_attr.fmt = impl_->z_out_needs_nhwc_transpose ? RKNN_TENSOR_NHWC : impl_->x_in_attrs[ti].fmt;
        const uint32_t x_tpl_bytes = std::max<uint32_t>(
            impl_->x_tpl_io_attr.size_with_stride,
            impl_->x_tpl_io_attr.n_elems * static_cast<uint32_t>(sizeof(float)));
        impl_->x_tpl_mem = rknn_create_mem(impl_->x_ctx, x_tpl_bytes);

        impl_->x_img_io_attr = impl_->x_in_attrs[ii];
        impl_->x_img_io_attr.type = RKNN_TENSOR_UINT8;
        impl_->x_img_io_attr.fmt = RKNN_TENSOR_NHWC;
        const uint32_t x_img_bytes = std::max<uint32_t>(
            impl_->x_img_io_attr.size_with_stride,
            static_cast<uint32_t>(instance_size_ * instance_size_ * 3));
        impl_->x_img_mem = rknn_create_mem(impl_->x_ctx, x_img_bytes);

        for (int i = 0; i < 2; ++i) {
            impl_->x_out_io_attrs[i] = impl_->x_out_attrs[i];
            impl_->x_out_io_attrs[i].type = RKNN_TENSOR_FLOAT32;
            const uint32_t ob = std::max<uint32_t>(
                impl_->x_out_io_attrs[i].size_with_stride,
                impl_->x_out_io_attrs[i].n_elems * static_cast<uint32_t>(sizeof(float)));
            impl_->x_out_mems[i] = rknn_create_mem(impl_->x_ctx, ob);
        }

        if (!impl_->z_in_mem || !impl_->z_out_mem || !impl_->x_tpl_mem || !impl_->x_img_mem ||
            !impl_->x_out_mems[0] || !impl_->x_out_mems[1]) {
            ok_zc = false;
        }
        if (ok_zc && rknn_set_io_mem(impl_->z_ctx, impl_->z_in_mem, &impl_->z_in_io_attr) < 0) ok_zc = false;
        if (ok_zc && rknn_set_io_mem(impl_->z_ctx, impl_->z_out_mem, &impl_->z_out_io_attr) < 0) ok_zc = false;
        if (ok_zc && rknn_set_io_mem(impl_->x_ctx, impl_->x_tpl_mem, &impl_->x_tpl_io_attr) < 0) ok_zc = false;
        if (ok_zc && rknn_set_io_mem(impl_->x_ctx, impl_->x_img_mem, &impl_->x_img_io_attr) < 0) ok_zc = false;
        for (int i = 0; ok_zc && i < 2; ++i) {
            if (rknn_set_io_mem(impl_->x_ctx, impl_->x_out_mems[i], &impl_->x_out_io_attrs[i]) < 0) ok_zc = false;
        }

        if (ok_zc) {
            impl_->zero_copy_active = true;
            std::fprintf(stderr,
                         "[RKNN] Zero-copy IO ACTIVE (z_in_wstride=%u, x_img_wstride=%u, x_tpl_elems=%u)\n",
                         impl_->z_in_io_attr.w_stride, impl_->x_img_io_attr.w_stride,
                         impl_->x_tpl_io_attr.n_elems);
        } else {
            std::fprintf(stderr, "[RKNN] Zero-copy setup failed; falling back to rknn_inputs_set/outputs_get\n");
            impl_->destroy_zero_copy_mems();
        }
    }

    build_grids_and_window();
    cls_outputs_are_logits_ = false;
    loaded_ = true;

    std::fprintf(stderr,
                 "[RKNN] Ready: exemplar=%d instance=%d score=%dx%d stride=%d tpl_idx=%d img_idx=%d transpose_z=%d zero_copy=%d\n",
                 exemplar_size_, instance_size_, score_size_, score_size_, total_stride_,
                 impl_->x_tpl_input_idx, impl_->x_img_input_idx,
                 impl_->z_out_needs_nhwc_transpose ? 1 : 0,
                 impl_->zero_copy_active ? 1 : 0);
    return true;
}

void LightTrackRknn::build_grids_and_window() {
    const int n = score_size_ * score_size_;
    window_.resize(n);
    grid_x_.resize(n);
    grid_y_.resize(n);

    std::vector<double> hanning(score_size_, 1.0);
    if (score_size_ > 1) {
        constexpr double kPi = 3.14159265358979323846;
        for (int i = 0; i < score_size_; ++i) {
            hanning[i] = 0.5 - 0.5 * std::cos(2.0 * kPi * i / (score_size_ - 1));
        }
    }
    const int half = score_size_ / 2;
    const int center_px = instance_size_ / 2;
    for (int r = 0; r < score_size_; ++r) {
        for (int c = 0; c < score_size_; ++c) {
            const int idx = r * score_size_ + c;
            window_[idx] = static_cast<float>(hanning[r] * hanning[c]);
            grid_x_[idx] = static_cast<float>((c - half) * total_stride_ + center_px);
            grid_y_[idx] = static_cast<float>((r - half) * total_stride_ + center_px);
        }
    }
}

bool LightTrackRknn::extract_template_feature(const FrameInput& frame,
                                              double cx, double cy, double w, double h,
                                              FeatureTensor& out_feat, double* out_rknn_ms) {
    const double wc_z = w + context_amount_ * (w + h);
    const double hc_z = h + context_amount_ * (w + h);
    const int s_z = std::max(1, static_cast<int>(std::llround(std::sqrt(std::max(1.0, wc_z * hc_z)))));
    if (frame.is_nv12) {
        rga_.get_subwindow_nv12(frame.data, frame.w, frame.h, cx, cy, exemplar_size_, s_z,
                                avg_chans_, policy_.model_expects_rgb, z_patch_,
                                frame.w_stride, frame.h_stride);
    } else {
        rga_.get_subwindow_bgr(frame.data, frame.w, frame.h, cx, cy, exemplar_size_, s_z, avg_chans_, z_patch_);
        if (policy_.model_expects_rgb) {
            for (size_t i = 0; i + 2 < z_patch_.size(); i += 3) std::swap(z_patch_[i], z_patch_[i + 2]);
        }
    }

    const auto t0 = Clock::now();
    const float* src = nullptr;
    size_t n_elems = 0;
    rknn_output out{};
    bool need_release = false;

    if (impl_->zero_copy_active) {
        copy_u8_image_with_stride(z_patch_.data(), exemplar_size_, exemplar_size_, 3,
                                  static_cast<uint8_t*>(impl_->z_in_mem->virt_addr),
                                  static_cast<int>(impl_->z_in_io_attr.w_stride));
        if (rknn_run(impl_->z_ctx, nullptr) < 0) return false;
        src = static_cast<const float*>(impl_->z_out_mem->virt_addr);
        n_elems = impl_->z_out_io_attr.n_elems;
    } else {
        rknn_input in{};
        in.index = 0;
        in.fmt = RKNN_TENSOR_NHWC;
        in.pass_through = 0;
        in.type = RKNN_TENSOR_UINT8;
        in.buf = z_patch_.data();
        in.size = static_cast<uint32_t>(z_patch_.size());
        if (rknn_inputs_set(impl_->z_ctx, 1, &in) < 0 || rknn_run(impl_->z_ctx, nullptr) < 0) {
            return false;
        }
        out.index = 0;
        out.want_float = 1;
        if (rknn_outputs_get(impl_->z_ctx, 1, &out, nullptr) < 0) {
            return false;
        }
        src = static_cast<const float*>(out.buf);
        n_elems = out.size / sizeof(float);
        need_release = true;
    }

    const auto& zout = impl_->z_out_attrs[0];
    out_feat.data.resize(n_elems);

    if (impl_->z_out_needs_nhwc_transpose && zout.n_dims == 4) {
        const int C = static_cast<int>(zout.dims[1]);
        const int H = static_cast<int>(zout.dims[2]);
        const int W = static_cast<int>(zout.dims[3]);
        out_feat.h = H;
        out_feat.w = W;
        out_feat.c = C;
        out_feat.is_nhwc = true;
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                float* dst_px = out_feat.data.data() + (static_cast<size_t>(y) * W + x) * C;
                for (int c = 0; c < C; ++c) {
                    dst_px[c] = src[(static_cast<size_t>(c) * H + y) * W + x];
                }
            }
        }
    } else {
        std::memcpy(out_feat.data.data(), src, n_elems * sizeof(float));
        if (zout.n_dims == 4) {
            const auto& xtpl = impl_->x_in_attrs[impl_->x_tpl_input_idx];
            if (xtpl.fmt == RKNN_TENSOR_NHWC) {
                out_feat.h = static_cast<int>(xtpl.dims[1]);
                out_feat.w = static_cast<int>(xtpl.dims[2]);
                out_feat.c = static_cast<int>(xtpl.dims[3]);
                out_feat.is_nhwc = true;
            } else {
                out_feat.c = static_cast<int>(xtpl.dims[1]);
                out_feat.h = static_cast<int>(xtpl.dims[2]);
                out_feat.w = static_cast<int>(xtpl.dims[3]);
                out_feat.is_nhwc = false;
            }
        }
    }

    if (need_release) rknn_outputs_release(impl_->z_ctx, 1, &out);
    if (std::getenv("LT_DEBUG_TENSORS")) {
        float mn = out_feat.data[0], mx = out_feat.data[0];
        double sum = 0.0;
        for (float v : out_feat.data) { if (v < mn) mn = v; if (v > mx) mx = v; sum += v; }
        std::fprintf(stderr, "[DBG] z_feat n=%zu min=%.4f max=%.4f mean=%.4f first4=[%.3f,%.3f,%.3f,%.3f]\n",
                     out_feat.data.size(), mn, mx, sum / out_feat.data.size(),
                     out_feat.data[0], out_feat.data[1], out_feat.data[2], out_feat.data[3]);
    }
    if (out_rknn_ms) *out_rknn_ms = elapsed_ms(t0);
    return true;
}

bool LightTrackRknn::run_search(const FeatureTensor& z_feat,
                                const std::vector<uint8_t>& x_patch,
                                std::vector<float>& out_cls,
                                std::vector<float>& out_bbox,
                                double* out_rknn_ms) {
    const auto t0 = Clock::now();
    if (impl_->zero_copy_active) {
        // Upload template feature into NPU DMA memory ONLY when it changed (Init / EMA / switch).
        if (impl_->last_uploaded_tpl_ptr != z_feat.data.data() ||
            impl_->last_uploaded_gen != impl_->tpl_upload_gen) {
            std::memcpy(impl_->x_tpl_mem->virt_addr, z_feat.data.data(), z_feat.data.size() * sizeof(float));
            impl_->last_uploaded_tpl_ptr = z_feat.data.data();
            impl_->last_uploaded_gen = impl_->tpl_upload_gen;
        }
        copy_u8_image_with_stride(x_patch.data(), instance_size_, instance_size_, 3,
                                  static_cast<uint8_t*>(impl_->x_img_mem->virt_addr),
                                  static_cast<int>(impl_->x_img_io_attr.w_stride));
        if (rknn_run(impl_->x_ctx, nullptr) < 0) return false;

        const int ci = impl_->x_cls_output_idx;
        const int bi = impl_->x_bbox_output_idx;
        const size_t cls_n = impl_->x_out_io_attrs[ci].n_elems;
        const size_t box_n = impl_->x_out_io_attrs[bi].n_elems;
        out_cls.resize(cls_n);
        out_bbox.resize(box_n);
        std::memcpy(out_cls.data(), impl_->x_out_mems[ci]->virt_addr, cls_n * sizeof(float));
        std::memcpy(out_bbox.data(), impl_->x_out_mems[bi]->virt_addr, box_n * sizeof(float));
        if (out_rknn_ms) *out_rknn_ms = elapsed_ms(t0);
        return true;
    }

    rknn_input inputs[2]{};
    const int ti = impl_->x_tpl_input_idx;
    const int ii = impl_->x_img_input_idx;

    inputs[0].index = static_cast<uint32_t>(ti);
    inputs[0].type = RKNN_TENSOR_FLOAT32;
    inputs[0].fmt = z_feat.is_nhwc ? RKNN_TENSOR_NHWC : RKNN_TENSOR_NCHW;
    inputs[0].pass_through = 0;
    inputs[0].buf = const_cast<float*>(z_feat.data.data());
    inputs[0].size = static_cast<uint32_t>(z_feat.data.size() * sizeof(float));

    inputs[1].index = static_cast<uint32_t>(ii);
    inputs[1].fmt = RKNN_TENSOR_NHWC;
    inputs[1].pass_through = 0;
    inputs[1].type = RKNN_TENSOR_UINT8;
    inputs[1].buf = const_cast<uint8_t*>(x_patch.data());
    inputs[1].size = static_cast<uint32_t>(x_patch.size());

    if (rknn_inputs_set(impl_->x_ctx, 2, inputs) < 0 || rknn_run(impl_->x_ctx, nullptr) < 0) {
        return false;
    }

    rknn_output outputs[2]{};
    outputs[0].index = 0;
    outputs[0].want_float = 1;
    outputs[1].index = 1;
    outputs[1].want_float = 1;
    if (rknn_outputs_get(impl_->x_ctx, 2, outputs, nullptr) < 0) {
        return false;
    }

    const rknn_output& cls_out = outputs[impl_->x_cls_output_idx];
    const rknn_output& box_out = outputs[impl_->x_bbox_output_idx];
    const size_t cls_n = cls_out.size / sizeof(float);
    const size_t box_n = box_out.size / sizeof(float);
    out_cls.resize(cls_n);
    out_bbox.resize(box_n);
    std::memcpy(out_cls.data(), cls_out.buf, cls_n * sizeof(float));
    std::memcpy(out_bbox.data(), box_out.buf, box_n * sizeof(float));

    rknn_outputs_release(impl_->x_ctx, 2, outputs);
    if (out_rknn_ms) *out_rknn_ms = elapsed_ms(t0);
    return true;
}

TrackResult LightTrackRknn::init(const uint8_t* bgr, int im_w, int im_h,
                                 double cx, double cy, double w, double h,
                                 double timestamp_s) {
    return init_impl(FrameInput{bgr, im_w, im_h, 0, 0, false}, cx, cy, w, h, timestamp_s);
}

TrackResult LightTrackRknn::init_nv12(const uint8_t* nv12, int im_w, int im_h,
                                      double cx, double cy, double w, double h,
                                      double timestamp_s,
                                      int w_stride, int h_stride) {
    return init_impl(FrameInput{nv12, im_w, im_h, w_stride, h_stride, true}, cx, cy, w, h, timestamp_s);
}

TrackResult LightTrackRknn::init_impl(const FrameInput& frame,
                                      double cx, double cy, double w, double h,
                                      double timestamp_s) {
    const auto t_start = Clock::now();
    reset_state();
    TrackResult res{};
    if (!loaded_) return res;

    const int im_w = frame.w;
    const int im_h = frame.h;
    avg_chans_ = frame.is_nv12
                     ? RgaOps::compute_mean_nv12(frame.data, im_w, im_h, frame.w_stride, frame.h_stride)
                     : RgaOps::compute_mean_bgr(frame.data, im_w, im_h);
    target_cx_ = std::clamp(cx, 0.0, static_cast<double>(im_w));
    target_cy_ = std::clamp(cy, 0.0, static_cast<double>(im_h));
    target_w_ = std::clamp(w, 4.0, static_cast<double>(im_w));
    target_h_ = std::clamp(h, 4.0, static_cast<double>(im_h));
    init_aspect_ = std::max(1e-3, target_w_ / std::max(1.0, target_h_));
    last_ts_ = timestamp_s;

    FeatureTensor z_feat;
    double rknn_ms = 0.0;
    if (!extract_template_feature(frame, target_cx_, target_cy_, target_w_, target_h_, z_feat, &rknn_ms)) {
        return res;
    }

    template_memory_.reset(z_feat);
    ++impl_->tpl_upload_gen;
    box_filter_.reset(target_cx_, target_cy_, target_w_, target_h_);
    anchor_cx_ = target_cx_;
    anchor_cy_ = target_cy_;
    anchor_w_ = target_w_;
    anchor_h_ = target_h_;
    has_recovery_anchor_ = true;
    status_ = TrackerStatus::TRACKING;

    res.status = status_;
    res.cx = target_cx_;
    res.cy = target_cy_;
    res.w = target_w_;
    res.h = target_h_;
    res.cls_score = 1.0;
    res.peak_separation = 1.0;
    res.anchor_similarity = 1.0;
    res.rknn_ms = rknn_ms;
    res.total_ms = elapsed_ms(t_start);
    return res;
}

TrackResult LightTrackRknn::track(const uint8_t* bgr, int im_w, int im_h, double timestamp_s) {
    return track_impl(FrameInput{bgr, im_w, im_h, 0, 0, false}, timestamp_s);
}

TrackResult LightTrackRknn::track_nv12(const uint8_t* nv12, int im_w, int im_h,
                                       double timestamp_s,
                                       int w_stride, int h_stride) {
    return track_impl(FrameInput{nv12, im_w, im_h, w_stride, h_stride, true}, timestamp_s);
}

TrackResult LightTrackRknn::track_impl(const FrameInput& frame, double timestamp_s) {
    const auto t_start = Clock::now();
    TrackResult res{};
    if (!loaded_ || status_ == TrackerStatus::IDLE || !template_memory_.has_anchor()) {
        res.status = status_;
        return res;
    }
    const int im_w = frame.w;
    const int im_h = frame.h;

    ++frame_counter_;
    double dt = (last_ts_ >= 0.0 && timestamp_s > last_ts_) ? (timestamp_s - last_ts_) : (1.0 / 30.0);
    last_ts_ = timestamp_s;

    const double pre_cx = target_cx_;
    const double pre_cy = target_cy_;
    const double pre_w = target_w_;
    const double pre_h = target_h_;

    // 1. Select search window (normal BoxFilter prediction vs LOST spiral recovery)
    double search_cx = target_cx_;
    double search_cy = target_cy_;
    double search_w = target_w_;
    double search_h = target_h_;
    int recovery_side = 0;
    bool recovery_scan = false;
    int active_tpl_idx = 0;

    if (status_ == TrackerStatus::LOST && policy_.spiral_recovery_enabled) {
        recovery_scan = true;
        if (lost_since_ < 0.0) lost_since_ = timestamp_s;
        const double lost_elapsed = std::max(0.0, timestamp_s - lost_since_);
        const double ax = has_recovery_anchor_ ? anchor_cx_ : target_cx_;
        const double ay = has_recovery_anchor_ ? anchor_cy_ : target_cy_;
        const double aw = has_recovery_anchor_ ? anchor_w_ : target_w_;
        const double ah = has_recovery_anchor_ ? anchor_h_ : target_h_;

        if (pending_valid_) {
            search_cx = pending_cx_;
            search_cy = pending_cy_;
            search_w = pending_w_;
            search_h = pending_h_;
            recovery_side = pending_recovery_side_;
            active_tpl_idx = pending_tpl_idx_;
        } else {
            RecoverySearchTile tile{};
            if (lost_elapsed < policy_.local_recovery_s) {
                tile = local_recovery_tile(im_w, im_h, aw, ah, recovery_tile_index_,
                                           instance_size_, exemplar_size_, ax, ay);
            } else if (recovery_anchor_revisit(recovery_attempt_)) {
                tile = recovery_anchor_tile(im_w, im_h, aw, ah, instance_size_, exemplar_size_, ax, ay);
            } else {
                tile = scale_aware_recovery_tile(im_w, im_h, aw, ah, recovery_tile_index_,
                                                 instance_size_, exemplar_size_, ax, ay);
            }
            if (policy_.template_memory_enabled && !template_memory_.local_anchor_fallback()) {
                active_tpl_idx = recovery_template_index(recovery_tile_index_, tile.tile_count,
                                                         template_memory_.adapted_count());
            } else {
                active_tpl_idx = 0;
            }
            ++recovery_attempt_;
            ++recovery_tile_index_;
            search_cx = tile.center_x;
            search_cy = tile.center_y;
            search_w = aw;
            search_h = ah;
            recovery_side = tile.side;
        }
    } else {
        if (policy_.log_box_filter_enabled && box_filter_.initialized() && status_ == TrackerStatus::TRACKING) {
            const BoxEstimate pred = box_filter_.predict(dt);
            search_cx = std::clamp(pred.x, 0.0, static_cast<double>(im_w));
            search_cy = std::clamp(pred.y, 0.0, static_cast<double>(im_h));
            search_w = std::clamp(pred.width, 4.0, static_cast<double>(im_w));
            search_h = std::clamp(pred.height, 4.0, static_cast<double>(im_h));
        }
        if (policy_.template_memory_enabled && template_memory_.has_adaptive() &&
            !template_memory_.local_anchor_fallback()) {
            active_tpl_idx = 1;
        }
    }

    // 2. Crop search subwindow
    const auto t_crop = Clock::now();
    double s_z = 1.0, scale_z = 1.0, s_x = 1.0;
    if (recovery_scan && recovery_side > 0) {
        s_x = static_cast<double>(recovery_side);
        s_z = std::max(1e-6, s_x * (static_cast<double>(exemplar_size_) / static_cast<double>(instance_size_)));
        scale_z = static_cast<double>(exemplar_size_) / s_z;
    } else {
        const double wc_z = search_w + context_amount_ * (search_w + search_h);
        const double hc_z = search_h + context_amount_ * (search_w + search_h);
        s_z = std::max(1e-6, std::sqrt(std::max(1e-6, wc_z * hc_z)));
        scale_z = static_cast<double>(exemplar_size_) / s_z;
        const double d_search = (instance_size_ - exemplar_size_) * 0.5;
        s_x = s_z + 2.0 * (d_search / scale_z);
    }

    if (frame.is_nv12) {
        rga_.get_subwindow_nv12(frame.data, im_w, im_h, search_cx, search_cy, instance_size_,
                                static_cast<int>(std::floor(s_x + 0.5)), avg_chans_,
                                policy_.model_expects_rgb, x_patch_,
                                frame.w_stride, frame.h_stride);
    } else {
        rga_.get_subwindow_bgr(frame.data, im_w, im_h, search_cx, search_cy, instance_size_,
                               static_cast<int>(std::floor(s_x + 0.5)), avg_chans_, x_patch_);
        if (policy_.model_expects_rgb) {
            for (size_t i = 0; i + 2 < x_patch_.size(); i += 3) std::swap(x_patch_[i], x_patch_[i + 2]);
        }
    }
    res.crop_ms = elapsed_ms(t_crop);

    // 3. Run RKNN search model
    const FeatureTensor& z_feat = template_memory_.get_feature(active_tpl_idx);
    if (!run_search(z_feat, x_patch_, cls_map_, bbox_map_, &res.rknn_ms)) {
        res.status = status_;
        res.cx = pre_cx; res.cy = pre_cy; res.w = pre_w; res.h = pre_h;
        res.total_ms = elapsed_ms(t_start);
        return res;
    }

    // 4. Decode cls map (auto-detect pre-sigmoided [0, 1] vs raw logits — zero double-sigmoid bug!)
    const auto t_post = Clock::now();
    const int n_cells = score_size_ * score_size_;
    if (frame_counter_ <= 2 && std::getenv("LT_DEBUG_TENSORS")) {
        float clo = cls_map_[0], chi = cls_map_[0];
        for (int i = 1; i < n_cells; ++i) { if (cls_map_[i] < clo) clo = cls_map_[i]; if (cls_map_[i] > chi) chi = cls_map_[i]; }
        float blo = bbox_map_[0], bhi = bbox_map_[0];
        for (float v : bbox_map_) { if (v < blo) blo = v; if (v > bhi) bhi = v; }
        std::fprintf(stderr, "[DBG] f=%llu raw_cls=[%.4f..%.4f] raw_box=[%.2f..%.2f] cls0..3=[%.3f,%.3f,%.3f,%.3f]\n",
                     static_cast<unsigned long long>(frame_counter_), clo, chi, blo, bhi,
                     cls_map_[0], cls_map_[1], cls_map_[2], cls_map_[3]);
    }
    if (!cls_outputs_are_logits_) {
        float lo = cls_map_[0], hi = cls_map_[0];
        for (int i = 1; i < n_cells; ++i) {
            if (cls_map_[i] < lo) lo = cls_map_[i];
            if (cls_map_[i] > hi) hi = cls_map_[i];
        }
        if (lo < -0.05f || hi > 1.05f) cls_outputs_are_logits_ = true;
    }
    for (int i = 0; i < n_cells; ++i) {
        cls_map_[i] = cls_outputs_are_logits_ ? sigmoid_f(cls_map_[i])
                                              : std::clamp(cls_map_[i], 0.0f, 1.0f);
    }

    // Post-process score + bbox regression
    const double scaled_w = std::max(search_w * scale_z, 1e-6);
    const double scaled_h = std::max(search_h * scale_z, 1e-6);
    const double ref_sz = std::max(sz_wh(scaled_w, scaled_h), 1e-6);
    const double ref_ratio = scaled_w / scaled_h;
    const double win_inf = recovery_scan ? 0.0 : window_influence_;

    int best_idx = 0;
    double best_pscore = -1.0;
    double best_penalty = 1.0;

    for (int i = 0; i < n_cells; ++i) {
        const double x1 = grid_x_[i] - bbox_map_[0 * n_cells + i];
        const double y1 = grid_y_[i] - bbox_map_[1 * n_cells + i];
        const double x2 = grid_x_[i] + bbox_map_[2 * n_cells + i];
        const double y2 = grid_y_[i] + bbox_map_[3 * n_cells + i];
        const double pw = std::max(x2 - x1, 1e-6);
        const double ph = std::max(y2 - y1, 1e-6);
        const double s_c = change_ratio(sz_wh(pw, ph) / ref_sz);
        const double r_c = change_ratio(ref_ratio / (pw / ph));
        const double pen = std::exp(-(r_c * s_c - 1.0) * penalty_k_);
        const double ps = (pen * cls_map_[i]) * (1.0 - win_inf) + window_[i] * win_inf;
        if (ps > best_pscore) {
            best_pscore = ps;
            best_idx = i;
            best_penalty = pen;
        }
    }

    const int r_max = best_idx / score_size_;
    const int c_max = best_idx % score_size_;
    const double best_cls = cls_map_[best_idx];

    const double stride_d = std::max(1.0, static_cast<double>(total_stride_));
    const int excl_c = std::clamp(static_cast<int>(std::ceil(0.5 * scaled_w / stride_d)) + 1, 3, 6);
    const int excl_r = std::clamp(static_cast<int>(std::ceil(0.5 * scaled_h / stride_d)) + 1, 3, 6);
    const PeakSeparationResult peak =
        compute_peak_separation(cls_map_.data(), score_size_, score_size_, r_max, c_max, excl_r, excl_c);

    std::vector<float> cls_sorted(cls_map_.begin(), cls_map_.begin() + n_cells);
    std::nth_element(cls_sorted.begin(), cls_sorted.begin() + (n_cells / 2), cls_sorted.end());
    const double bg_median = static_cast<double>(cls_sorted[n_cells / 2]);

    const double bx1 = grid_x_[best_idx] - bbox_map_[0 * n_cells + best_idx];
    const double by1 = grid_y_[best_idx] - bbox_map_[1 * n_cells + best_idx];
    const double bx2 = grid_x_[best_idx] + bbox_map_[2 * n_cells + best_idx];
    const double by2 = grid_y_[best_idx] + bbox_map_[3 * n_cells + best_idx];
    const double center_px = static_cast<double>(instance_size_ / 2);
    const double safe_scale_z = std::max(scale_z, 1e-6);

    const double peak_dist_crop = std::hypot(static_cast<double>(grid_x_[best_idx]) - center_px,
                                             static_cast<double>(grid_y_[best_idx]) - center_px);
    const bool peak_centered = peak_dist_crop <= (std::max(scaled_w, scaled_h) * 0.65 + 32.0);
    const double eff_min_sep = effective_peak_separation_threshold(
        policy_.min_peak_separation, recovery_scan, best_cls, peak_centered, bg_median);
    const bool peak_ok = (!policy_.peak_separation_enabled) || (peak.separation >= eff_min_sep);
    const bool ambiguous_peak = policy_.peak_separation_enabled && (peak.separation < policy_.ambiguous_peak_separation);

    const double pred_cx = search_cx + (0.5 * (bx1 + bx2) - center_px) / safe_scale_z;
    const double pred_cy = search_cy + (0.5 * (by1 + by2) - center_px) / safe_scale_z;
    const double pred_w = (bx2 - bx1) / safe_scale_z;
    const double pred_h = (by2 - by1) / safe_scale_z;
    const double lr_eff = best_penalty * best_cls * lr_;

    const auto [clamped_w, clamped_h] =
        clamp_box_aspect_and_step(pred_w, pred_h, search_w, search_h, lr_eff, init_aspect_);
    const double meas_cx = std::clamp(pred_cx, 0.0, static_cast<double>(im_w));
    const double meas_cy = std::clamp(pred_cy, 0.0, static_cast<double>(im_h));
    const double meas_w = std::clamp(clamped_w, 4.0, static_cast<double>(im_w));
    const double meas_h = std::clamp(clamped_h, 4.0, static_cast<double>(im_h));

    res.cls_score = best_cls;
    res.peak_separation = peak.separation;
    res.alternative_peak = peak.alternative;
    res.recovery_scan = recovery_scan;
    res.active_template_index = active_tpl_idx;

    auto hold_prior = [&](TrackerStatus new_status) {
        status_ = new_status;
        res.status = status_;
        res.cx = pre_cx;
        res.cy = pre_cy;
        res.w = pre_w;
        res.h = pre_h;
        res.post_ms = elapsed_ms(t_post);
        res.total_ms = elapsed_ms(t_start);
        return res;
    };

    // 5. Spiral Recovery confirmation + immutable Init anchor cosine verification
    if (recovery_scan) {
        if (best_cls < policy_.confidence_lost_threshold || !peak_ok) {
            clear_pending();
            return hold_prior(TrackerStatus::LOST);
        }
        const int required_hits = policy_.reacquisition_confirmations + (active_tpl_idx > 0 ? 1 : 0);
        if (pending_valid_ && same_recovery_candidate(meas_cx, meas_cy, meas_w, meas_h,
                                                      pending_cx_, pending_cy_, pending_w_, pending_h_)) {
            ++pending_hits_;
            pending_cx_ = meas_cx; pending_cy_ = meas_cy; pending_w_ = meas_w; pending_h_ = meas_h;
        } else {
            pending_valid_ = true;
            pending_hits_ = 1;
            pending_cx_ = meas_cx; pending_cy_ = meas_cy; pending_w_ = meas_w; pending_h_ = meas_h;
            pending_tpl_idx_ = active_tpl_idx;
            pending_recovery_side_ = recovery_side;
        }
        if (pending_hits_ < required_hits) {
            return hold_prior(TrackerStatus::LOST);
        }
        if (policy_.template_memory_enabled) {
            FeatureTensor cand_feat;
            double z_ms = 0.0;
            double sim = -1.0;
            const bool ok_ext = extract_template_feature(frame, meas_cx, meas_cy, meas_w, meas_h, cand_feat, &z_ms);
            res.rknn_ms += z_ms;
            if (!ok_ext || !template_memory_.verify_recovery_candidate(cand_feat, &sim)) {
                res.anchor_similarity = sim;
                clear_pending();
                if (active_tpl_idx > 0) template_memory_.set_local_anchor_fallback(true);
                return hold_prior(TrackerStatus::LOST);
            }
            res.anchor_similarity = sim;
        }

        // Confirmed reacquisition! Reset BoxFilter WITHOUT double correct() on same frame!
        clear_pending();
        lost_since_ = -1.0;
        recovery_attempt_ = 0;
        recovery_tile_index_ = 0;
        low_conf_streak_ = 0;
        template_memory_.set_local_anchor_fallback(false);
        status_ = TrackerStatus::TRACKING;
        target_cx_ = meas_cx; target_cy_ = meas_cy; target_w_ = meas_w; target_h_ = meas_h;
        anchor_cx_ = meas_cx; anchor_cy_ = meas_cy; anchor_w_ = meas_w; anchor_h_ = meas_h;
        has_recovery_anchor_ = true;
        if (policy_.log_box_filter_enabled) {
            box_filter_.reset(target_cx_, target_cy_, target_w_, target_h_);
        }
        res.status = status_;
        res.cx = target_cx_; res.cy = target_cy_; res.w = target_w_; res.h = target_h_;
        res.reacquired = true;
        res.post_ms = elapsed_ms(t_post);
        res.total_ms = elapsed_ms(t_start);
        return res;
    }

    // 6. Standard tracking gate
    if (best_cls < policy_.confidence_lost_threshold || !peak_ok) {
        clear_pending();
        ++low_conf_streak_;
        const TrackerStatus ns = (low_conf_streak_ >= policy_.lost_miss_threshold)
                                     ? TrackerStatus::LOST
                                     : TrackerStatus::UNCERTAIN;
        if (ns == TrackerStatus::LOST && lost_since_ < 0.0) lost_since_ = timestamp_s;
        return hold_prior(ns);
    }

    if (ambiguous_peak) {
        const int req = std::max(2, policy_.reacquisition_confirmations);
        if (pending_valid_ && same_recovery_candidate(meas_cx, meas_cy, meas_w, meas_h,
                                                      pending_cx_, pending_cy_, pending_w_, pending_h_)) {
            ++pending_hits_;
            pending_cx_ = meas_cx; pending_cy_ = meas_cy; pending_w_ = meas_w; pending_h_ = meas_h;
        } else {
            pending_valid_ = true;
            pending_hits_ = 1;
            pending_cx_ = meas_cx; pending_cy_ = meas_cy; pending_w_ = meas_w; pending_h_ = meas_h;
            pending_tpl_idx_ = active_tpl_idx;
            pending_recovery_side_ = 0;
        }
        if (pending_hits_ < req) {
            return hold_prior(TrackerStatus::UNCERTAIN);
        }
    }

    clear_pending();
    low_conf_streak_ = 0;
    lost_since_ = -1.0;
    recovery_attempt_ = 0;
    recovery_tile_index_ = 0;
    status_ = TrackerStatus::TRACKING;

    // 7. Log-size Joseph-form BoxFilter (no double reset+correct!)
    if (policy_.log_box_filter_enabled) {
        if (!box_filter_.initialized() || dt > 0.5) {
            box_filter_.reset(meas_cx, meas_cy, meas_w, meas_h);
            target_cx_ = meas_cx; target_cy_ = meas_cy; target_w_ = meas_w; target_h_ = meas_h;
        } else {
            const double c_clamped = std::clamp(best_cls, 0.05, 0.99);
            const double inv2 = (1.0 / c_clamped) * (1.0 / c_clamped);
            const double center_var = std::max(1.0, 2.25 * inv2);
            const double log_size_var = std::max(0.0004, 0.0025 * inv2);
            const BoxEstimate est = box_filter_.correct(meas_cx, meas_cy, meas_w, meas_h, dt, center_var, log_size_var);
            target_cx_ = std::clamp(est.x, 0.0, static_cast<double>(im_w));
            target_cy_ = std::clamp(est.y, 0.0, static_cast<double>(im_h));
            target_w_ = std::clamp(est.width, 4.0, static_cast<double>(im_w));
            target_h_ = std::clamp(est.height, 4.0, static_cast<double>(im_h));
        }
    } else {
        target_cx_ = meas_cx; target_cy_ = meas_cy; target_w_ = meas_w; target_h_ = meas_h;
    }

    anchor_cx_ = target_cx_; anchor_cy_ = target_cy_; anchor_w_ = target_w_; anchor_h_ = target_h_;
    has_recovery_anchor_ = true;

    // 8. Slow EMA adaptive template update (immutable Init anchor NEVER mutated)
    if (policy_.template_memory_enabled) {
        const double disp = std::hypot(target_cx_ - pre_cx, target_cy_ - pre_cy);
        const double diag = std::max(1.0, std::hypot(target_w_, target_h_));
        const bool scale_ok = !scale_needs_confirmation(target_w_, target_h_, pre_w, pre_h, policy_.scale_jump_ratio);
        bool aspect_ok = true;
        if (init_aspect_ > 0.0 && target_h_ > 1.0) {
            const double cur_ar = target_w_ / target_h_;
            aspect_ok = (cur_ar >= 0.85 * init_aspect_) && (cur_ar <= 1.18 * init_aspect_);
        }
        const bool stable = (best_cls >= 0.85) && !ambiguous_peak && scale_ok && aspect_ok && (disp <= 0.15 * diag);
        if (template_memory_.should_capture(frame_counter_, stable)) {
            FeatureTensor cand_feat;
            double z_ms = 0.0;
            if (extract_template_feature(frame, target_cx_, target_cy_, target_w_, target_h_, cand_feat, &z_ms)) {
                res.rknn_ms += z_ms;
                double sim = -1.0;
                if (template_memory_.try_update_adaptive(cand_feat, frame_counter_, &sim)) {
                    ++impl_->tpl_upload_gen;
                }
                res.anchor_similarity = sim;
            }
        }
    }

    res.status = status_;
    res.cx = target_cx_; res.cy = target_cy_; res.w = target_w_; res.h = target_h_;
    res.post_ms = elapsed_ms(t_post);
    res.total_ms = elapsed_ms(t_start);
    return res;
}

}  // namespace lt

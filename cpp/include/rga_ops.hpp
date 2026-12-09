#pragma once

#include <array>
#include <cstdint>
#include <vector>

namespace lt {

struct CropInfo {
    int context_xmin = 0;
    int context_xmax = 0;
    int context_ymin = 0;
    int context_ymax = 0;
};

class RgaOps {
public:
    RgaOps();
    ~RgaOps() = default;

    bool rga_available() const { return rga_ok_; }

    // Convert NV12 or UYVY frame (w x h) into contiguous BGR888 buffer (w * h * 3).
    bool nv12_to_bgr(const uint8_t* nv12, int w, int h, std::vector<uint8_t>& out_bgr,
                     int w_stride = 0, int h_stride = 0);
    bool uyvy_to_bgr(const uint8_t* uyvy, int w, int h, std::vector<uint8_t>& out_bgr);

    // Convert BGR888 frame (w x h, even dims) into contiguous NV12 (for synthetic/tests).
    static void bgr_to_nv12(const uint8_t* bgr, int w, int h, std::vector<uint8_t>& out_nv12);

    // Resize 3-channel (BGR888 or RGB888) image using RGA2 when aligned, else fixed-point bilinear CPU.
    bool resize_bgr(const uint8_t* src, int sw, int sh, uint8_t* dst, int dw, int dh);

    // LightTrack subwindow extraction from BGR: allocates ONLY the sz x sz ROI (never full-frame pad).
    void get_subwindow_bgr(const uint8_t* bgr, int im_w, int im_h,
                           double cx, double cy, int model_sz, int original_sz,
                           const std::array<float, 3>& avg_chans,
                           std::vector<uint8_t>& out_patch,
                           CropInfo* out_info = nullptr);

    // Direct LightTrack subwindow extraction from V4L2/MPP NV12 frame:
    // Single-pass RGA2 hardware crop + NV12->RGB/BGR + bilinear resize (zero full-frame BGR copy).
    void get_subwindow_nv12(const uint8_t* nv12, int im_w, int im_h,
                            double cx, double cy, int model_sz, int original_sz,
                            const std::array<float, 3>& avg_chans_bgr,
                            bool want_rgb,
                            std::vector<uint8_t>& out_patch,
                            int w_stride = 0, int h_stride = 0,
                            CropInfo* out_info = nullptr);

    static std::array<float, 3> compute_mean_bgr(const uint8_t* bgr, int w, int h);
    static std::array<float, 3> compute_mean_nv12(const uint8_t* nv12, int w, int h,
                                                  int w_stride = 0, int h_stride = 0);
    // Draw HUD target reticle: outer corner brackets + center crosshair (with dark contrast outline).
    // If fixed_visual_size > 0, brackets use a fixed square size while tracker/PN keep true target w x h.
    static void draw_box_bgr(uint8_t* bgr, int w, int h,
                             double cx, double cy, double bw, double bh,
                             uint8_t b, uint8_t g, uint8_t r,
                             int thickness = 2, int fixed_visual_size = 0);

private:
    bool rga_ok_ = false;
    std::vector<uint8_t> scratch_roi_;
};

}  // namespace lt

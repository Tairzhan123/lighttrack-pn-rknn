#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "rga_ops.hpp"

namespace lt {

enum class SourceKind {
    V4L2,
    VIDEO_FILE,
    SYNTHETIC,
};

struct FrameSourceConfig {
    SourceKind kind = SourceKind::SYNTHETIC;
    std::string device_or_path;
    int width = 1280;
    int height = 720;
    int fps = 30;
    std::string pixel_format = "NV12";  // NV12 or UYVY for V4L2
    bool loop_video = true;
    bool prefer_nv12 = false;  // Enable direct NV12 pipeline on VIDEO_FILE / SYNTHETIC too (always on for V4L2 NV12)
};

// Zero-copy view into an NV12 frame (direct V4L2 mmap buffer or internal NV12 buffer).
struct Nv12Frame {
    const uint8_t* data = nullptr;
    int width = 0;
    int height = 0;
    int w_stride = 0;
    int h_stride = 0;
    int v4l2_buf_index = -1;  // >= 0: active V4L2 mmap buffer, must be returned via release_nv12()
    double timestamp_s = 0.0;
};

class FrameSource {
public:
    FrameSource(const FrameSourceConfig& cfg, RgaOps& rga);
    ~FrameSource();

    FrameSource(const FrameSource&) = delete;
    FrameSource& operator=(const FrameSource&) = delete;

    bool open();
    void close();
    bool read_bgr(std::vector<uint8_t>& out_bgr, double* out_ts_s = nullptr);

    // Direct zero-copy NV12 acquisition (skips full-frame NV12->BGR conversion).
    bool supports_nv12() const;
    bool acquire_nv12(Nv12Frame& out_frame);
    void release_nv12(Nv12Frame& frame);

    int width() const { return width_; }
    int height() const { return height_; }
    bool is_open() const { return opened_; }

private:
    bool open_v4l2();
    bool open_video_pipe();
    bool read_v4l2(std::vector<uint8_t>& out_bgr);
    bool acquire_v4l2_nv12(Nv12Frame& out_frame);
    bool read_video_pipe_bytes(uint8_t* dst, size_t expected);
    bool read_video_pipe(std::vector<uint8_t>& out_bgr);
    void render_synthetic(std::vector<uint8_t>& out_bgr);

    FrameSourceConfig cfg_;
    RgaOps& rga_;
    int width_ = 1280;
    int height_ = 720;
    bool opened_ = false;

    // V4L2 state
    int fd_ = -1;
    bool is_mplane_ = false;
    uint32_t fourcc_ = 0;
    int v4l2_bytesperline_ = 0;
    struct MappedBuf {
        void* start = nullptr;
        size_t length = 0;
    };
    std::vector<MappedBuf> bufs_;

    // GStreamer / NV12 pipe state
    FILE* pipe_ = nullptr;
    bool pipe_is_nv12_ = false;
    std::vector<uint8_t> raw_nv12_;
    std::vector<uint8_t> synth_bgr_tmp_;

    // Synthetic state
    int synth_frame_ = 0;
};

}  // namespace lt

#include "frame_source.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>

#if defined(__linux__)
#include <cerrno>
#include <fcntl.h>
#include <linux/videodev2.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/select.h>
#include <unistd.h>
#endif

namespace lt {

namespace {

double monotonic_seconds() {
    using Clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
}

#if defined(__linux__)
int xioctl(int fd, unsigned long req, void* arg) {
    int r = 0;
    do {
        r = ::ioctl(fd, req, arg);
    } while (r == -1 && errno == EINTR);
    return r;
}
#endif

}  // namespace

FrameSource::FrameSource(const FrameSourceConfig& cfg, RgaOps& rga)
    : cfg_(cfg), rga_(rga), width_(cfg.width), height_(cfg.height) {}

FrameSource::~FrameSource() { close(); }

bool FrameSource::open() {
    close();
    if (cfg_.kind == SourceKind::SYNTHETIC) {
        opened_ = true;
        return true;
    }
    if (cfg_.kind == SourceKind::VIDEO_FILE) {
        return open_video_pipe();
    }
    return open_v4l2();
}

void FrameSource::close() {
    opened_ = false;
    if (pipe_) {
        ::pclose(pipe_);
        pipe_ = nullptr;
    }
#if defined(__linux__)
    if (fd_ >= 0) {
        uint32_t type = is_mplane_ ? V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE : V4L2_BUF_TYPE_VIDEO_CAPTURE;
        xioctl(fd_, VIDIOC_STREAMOFF, &type);
        for (auto& b : bufs_) {
            if (b.start && b.start != MAP_FAILED) ::munmap(b.start, b.length);
        }
        bufs_.clear();
        ::close(fd_);
        fd_ = -1;
    }
#endif
}

bool FrameSource::open_v4l2() {
#if !defined(__linux__)
    std::fprintf(stderr, "[FrameSource] V4L2 is only supported on Linux\n");
    return false;
#else
    fd_ = ::open(cfg_.device_or_path.c_str(), O_RDWR | O_NONBLOCK);
    if (fd_ < 0) {
        std::fprintf(stderr, "[FrameSource] Cannot open %s: %s\n", cfg_.device_or_path.c_str(), std::strerror(errno));
        return false;
    }

    v4l2_capability cap{};
    if (xioctl(fd_, VIDIOC_QUERYCAP, &cap) < 0) {
        std::fprintf(stderr, "[FrameSource] VIDIOC_QUERYCAP failed\n");
        close();
        return false;
    }
    const uint32_t caps = (cap.capabilities & V4L2_CAP_DEVICE_CAPS) ? cap.device_caps : cap.capabilities;
    is_mplane_ = (caps & V4L2_CAP_VIDEO_CAPTURE_MPLANE) && !(caps & V4L2_CAP_VIDEO_CAPTURE);
    const uint32_t buf_type = is_mplane_ ? V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE : V4L2_BUF_TYPE_VIDEO_CAPTURE;
    fourcc_ = (cfg_.pixel_format == "UYVY") ? V4L2_PIX_FMT_UYVY : V4L2_PIX_FMT_NV12;

    v4l2_format fmt{};
    fmt.type = buf_type;
    if (is_mplane_) {
        fmt.fmt.pix_mp.width = static_cast<uint32_t>(cfg_.width);
        fmt.fmt.pix_mp.height = static_cast<uint32_t>(cfg_.height);
        fmt.fmt.pix_mp.pixelformat = fourcc_;
        fmt.fmt.pix_mp.field = V4L2_FIELD_NONE;
        fmt.fmt.pix_mp.num_planes = 1;
    } else {
        fmt.fmt.pix.width = static_cast<uint32_t>(cfg_.width);
        fmt.fmt.pix.height = static_cast<uint32_t>(cfg_.height);
        fmt.fmt.pix.pixelformat = fourcc_;
        fmt.fmt.pix.field = V4L2_FIELD_NONE;
    }
    if (xioctl(fd_, VIDIOC_S_FMT, &fmt) < 0) {
        std::fprintf(stderr, "[FrameSource] VIDIOC_S_FMT failed: %s\n", std::strerror(errno));
        close();
        return false;
    }
    width_ = is_mplane_ ? static_cast<int>(fmt.fmt.pix_mp.width) : static_cast<int>(fmt.fmt.pix.width);
    height_ = is_mplane_ ? static_cast<int>(fmt.fmt.pix_mp.height) : static_cast<int>(fmt.fmt.pix.height);
    const int bpl = is_mplane_ ? static_cast<int>(fmt.fmt.pix_mp.plane_fmt[0].bytesperline)
                               : static_cast<int>(fmt.fmt.pix.bytesperline);
    v4l2_bytesperline_ = (bpl >= width_) ? bpl : width_;

    v4l2_requestbuffers req{};
    req.count = 4;
    req.type = buf_type;
    req.memory = V4L2_MEMORY_MMAP;
    if (xioctl(fd_, VIDIOC_REQBUFS, &req) < 0 || req.count < 2) {
        std::fprintf(stderr, "[FrameSource] VIDIOC_REQBUFS failed\n");
        close();
        return false;
    }

    bufs_.resize(req.count);
    for (uint32_t i = 0; i < req.count; ++i) {
        v4l2_buffer b{};
        v4l2_plane planes[1]{};
        b.type = buf_type;
        b.memory = V4L2_MEMORY_MMAP;
        b.index = i;
        if (is_mplane_) {
            b.m.planes = planes;
            b.length = 1;
        }
        if (xioctl(fd_, VIDIOC_QUERYBUF, &b) < 0) {
            close();
            return false;
        }
        const size_t len = is_mplane_ ? planes[0].length : b.length;
        const off_t off = is_mplane_ ? planes[0].m.mem_offset : b.m.offset;
        void* ptr = ::mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, off);
        if (ptr == MAP_FAILED) {
            close();
            return false;
        }
        bufs_[i] = MappedBuf{ptr, len};
        if (xioctl(fd_, VIDIOC_QBUF, &b) < 0) {
            close();
            return false;
        }
    }

    uint32_t stream_type = buf_type;
    if (xioctl(fd_, VIDIOC_STREAMON, &stream_type) < 0) {
        std::fprintf(stderr, "[FrameSource] VIDIOC_STREAMON failed: %s\n", std::strerror(errno));
        close();
        return false;
    }
    opened_ = true;
    std::fprintf(stderr, "[FrameSource] V4L2 open %s (%dx%d stride=%d %s mplane=%d nv12_direct=%d)\n",
                 cfg_.device_or_path.c_str(), width_, height_, v4l2_bytesperline_,
                 cfg_.pixel_format.c_str(), is_mplane_ ? 1 : 0, supports_nv12() ? 1 : 0);
    return true;
#endif
}

bool FrameSource::open_video_pipe() {
    // decodebin uses Rockchip mppvideodec hardware decode (H.264/H.265).
    // When width or height is not 64-aligned (e.g. 540x960), mppvideodec outputs NV12
    // with 64-byte DMA stride/height padding, and a single NV12->NV12 videoconvert acts
    // as a passthrough no-op. Routing through I420->NV12 forces tightly-packed w*h*3/2 frames.
    pipe_is_nv12_ = cfg_.prefer_nv12 && (width_ % 2 == 0) && (height_ % 2 == 0);
    char cmd[1024];
    if (pipe_is_nv12_) {
        std::snprintf(
            cmd, sizeof(cmd),
            "gst-launch-1.0 -q filesrc location=\"%s\" ! decodebin ! videoscale ! videoconvert ! "
            "video/x-raw,format=I420,width=%d,height=%d ! videoconvert ! "
            "video/x-raw,format=NV12,width=%d,height=%d ! fdsink fd=1 2>/dev/null",
            cfg_.device_or_path.c_str(), width_, height_, width_, height_);
    } else {
        std::snprintf(
            cmd, sizeof(cmd),
            "gst-launch-1.0 -q filesrc location=\"%s\" ! decodebin ! videoscale ! videoconvert ! "
            "video/x-raw,format=BGR,width=%d,height=%d ! fdsink fd=1 2>/dev/null",
            cfg_.device_or_path.c_str(), width_, height_);
    }
    pipe_ = ::popen(cmd, "r");
    if (!pipe_) {
        std::fprintf(stderr, "[FrameSource] Failed to start GStreamer pipe for %s\n", cfg_.device_or_path.c_str());
        return false;
    }
    raw_nv12_.resize(pipe_is_nv12_ ? (static_cast<size_t>(width_) * height_ * 3 / 2)
                                   : (static_cast<size_t>(width_) * height_ * 3));
    opened_ = true;
    return true;
}

bool FrameSource::supports_nv12() const {
    if (cfg_.kind == SourceKind::V4L2) {
#if defined(__linux__)
        return fourcc_ == V4L2_PIX_FMT_NV12;
#else
        return false;
#endif
    }
    return cfg_.prefer_nv12 && (width_ % 2 == 0) && (height_ % 2 == 0);
}

bool FrameSource::acquire_v4l2_nv12(Nv12Frame& out_frame) {
#if !defined(__linux__)
    (void)out_frame;
    return false;
#else
    fd_set fds;
    FD_ZERO(&fds);
    FD_SET(fd_, &fds);
    timeval tv{1, 0};
    if (::select(fd_ + 1, &fds, nullptr, nullptr, &tv) <= 0) return false;

    const uint32_t buf_type = is_mplane_ ? V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE : V4L2_BUF_TYPE_VIDEO_CAPTURE;
    v4l2_buffer b{};
    v4l2_plane planes[1]{};
    b.type = buf_type;
    b.memory = V4L2_MEMORY_MMAP;
    if (is_mplane_) {
        b.m.planes = planes;
        b.length = 1;
    }
    if (xioctl(fd_, VIDIOC_DQBUF, &b) < 0) return false;

    // Drain any queued older frames (non-blocking) so tracker ALWAYS gets the freshest camera frame!
    while (true) {
        v4l2_buffer next{};
        v4l2_plane next_planes[1]{};
        next.type = buf_type;
        next.memory = V4L2_MEMORY_MMAP;
        if (is_mplane_) {
            next.m.planes = next_planes;
            next.length = 1;
        }
        if (::ioctl(fd_, VIDIOC_DQBUF, &next) < 0) {
            break;  // EAGAIN: b is the freshest frame
        }
        // Return stale buffer b immediately and advance to next.
        xioctl(fd_, VIDIOC_QBUF, &b);
        b = next;
        if (is_mplane_) {
            planes[0] = next_planes[0];
            b.m.planes = planes;
        }
    }

    out_frame.data = static_cast<const uint8_t*>(bufs_[b.index].start);
    out_frame.width = width_;
    out_frame.height = height_;
    out_frame.w_stride = (v4l2_bytesperline_ >= width_) ? v4l2_bytesperline_ : width_;
    out_frame.h_stride = height_;
    out_frame.v4l2_buf_index = static_cast<int>(b.index);
    out_frame.timestamp_s = monotonic_seconds();
    return true;
#endif
}

void FrameSource::release_nv12(Nv12Frame& frame) {
#if defined(__linux__)
    if (fd_ >= 0 && frame.v4l2_buf_index >= 0) {
        const uint32_t buf_type = is_mplane_ ? V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE : V4L2_BUF_TYPE_VIDEO_CAPTURE;
        v4l2_buffer b{};
        v4l2_plane planes[1]{};
        b.type = buf_type;
        b.memory = V4L2_MEMORY_MMAP;
        b.index = static_cast<uint32_t>(frame.v4l2_buf_index);
        if (is_mplane_) {
            b.m.planes = planes;
            b.length = 1;
        }
        xioctl(fd_, VIDIOC_QBUF, &b);
    }
#endif
    frame.data = nullptr;
    frame.v4l2_buf_index = -1;
}

bool FrameSource::read_v4l2(std::vector<uint8_t>& out_bgr) {
#if !defined(__linux__)
    (void)out_bgr;
    return false;
#else
    Nv12Frame f{};
    if (!acquire_v4l2_nv12(f)) return false;
    bool ok = (fourcc_ == V4L2_PIX_FMT_UYVY)
                  ? rga_.uyvy_to_bgr(f.data, width_, height_, out_bgr)
                  : rga_.nv12_to_bgr(f.data, width_, height_, out_bgr, f.w_stride, f.h_stride);
    release_nv12(f);
    return ok;
#endif
}

bool FrameSource::read_video_pipe_bytes(uint8_t* dst, size_t expected) {
    if (!pipe_) return false;
    size_t got = 0;
    while (got < expected) {
        const size_t n = std::fread(dst + got, 1, expected - got, pipe_);
        if (n == 0) {
            if (cfg_.loop_video) {
                ::pclose(pipe_);
                pipe_ = nullptr;
                if (!open_video_pipe()) return false;
                got = 0;
                continue;
            }
            return false;
        }
        got += n;
    }
    return true;
}

bool FrameSource::read_video_pipe(std::vector<uint8_t>& out_bgr) {
    if (!read_video_pipe_bytes(raw_nv12_.data(), raw_nv12_.size())) return false;
    if (pipe_is_nv12_) {
        return rga_.nv12_to_bgr(raw_nv12_.data(), width_, height_, out_bgr);
    }
    out_bgr = raw_nv12_;
    return true;
}

bool FrameSource::acquire_nv12(Nv12Frame& out_frame) {
    out_frame = Nv12Frame{};
    if (!opened_ || !supports_nv12()) return false;
    if (cfg_.kind == SourceKind::V4L2) {
        return acquire_v4l2_nv12(out_frame);
    }
    if (cfg_.kind == SourceKind::VIDEO_FILE) {
        if (!read_video_pipe_bytes(raw_nv12_.data(), raw_nv12_.size())) return false;
    } else {
        render_synthetic(synth_bgr_tmp_);
        RgaOps::bgr_to_nv12(synth_bgr_tmp_.data(), width_, height_, raw_nv12_);
    }
    out_frame.data = raw_nv12_.data();
    out_frame.width = width_;
    out_frame.height = height_;
    out_frame.w_stride = width_;
    out_frame.h_stride = height_;
    out_frame.v4l2_buf_index = -1;
    out_frame.timestamp_s = monotonic_seconds();
    return true;
}

void FrameSource::render_synthetic(std::vector<uint8_t>& out_bgr) {
    out_bgr.resize(static_cast<size_t>(width_) * height_ * 3);
    // Textured checkerboard background + moving high-contrast target for testing
    const int f = synth_frame_++;
    for (int y = 0; y < height_; ++y) {
        uint8_t* row = out_bgr.data() + static_cast<size_t>(y) * width_ * 3;
        const uint8_t base = ((y / 40) & 1) ? 45 : 65;
        for (int x = 0; x < width_; ++x) {
            const uint8_t v = ((x / 40) & 1) ? base : static_cast<uint8_t>(base + 18);
            row[x * 3 + 0] = v;
            row[x * 3 + 1] = static_cast<uint8_t>(v + 6);
            row[x * 3 + 2] = v;
        }
    }
    const double t = f * 0.04;
    const int cx = static_cast<int>(width_ * 0.5 + std::cos(t) * (width_ * 0.28));
    const int cy = static_cast<int>(height_ * 0.5 + std::sin(t * 1.3) * (height_ * 0.25));
    const int half = 48;
    for (int y = std::max(0, cy - half); y < std::min(height_, cy + half); ++y) {
        uint8_t* row = out_bgr.data() + static_cast<size_t>(y) * width_ * 3;
        for (int x = std::max(0, cx - half); x < std::min(width_, cx + half); ++x) {
            const bool inner = (std::abs(x - cx) < 22 && std::abs(y - cy) < 22);
            row[x * 3 + 0] = inner ? 240 : 30;
            row[x * 3 + 1] = inner ? 220 : 80;
            row[x * 3 + 2] = inner ? 40 : 235;
        }
    }
}

bool FrameSource::read_bgr(std::vector<uint8_t>& out_bgr, double* out_ts_s) {
    if (!opened_) return false;
    bool ok = false;
    if (cfg_.kind == SourceKind::SYNTHETIC) {
        render_synthetic(out_bgr);
        ok = true;
    } else if (cfg_.kind == SourceKind::VIDEO_FILE) {
        ok = read_video_pipe(out_bgr);
    } else {
        ok = read_v4l2(out_bgr);
    }
    if (ok && out_ts_s) *out_ts_s = monotonic_seconds();
    return ok;
}

}  // namespace lt

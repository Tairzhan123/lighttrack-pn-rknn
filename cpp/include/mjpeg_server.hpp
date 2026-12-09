#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace lt {

struct PreviewStatus {
    uint64_t frames = 0;
    double fps = 0.0;
    std::string state = "IDLE (drag box)";
    bool tracking = false;
    double score = 0.0;
    bool has_score = false;
    double peak_separation = 0.0;
    bool has_peak_sep = false;
    double track_ms = 0.0;
    double rknn_ms = 0.0;
    double crop_ms = 0.0;
    bool has_timing = false;
    int active_template_index = -1;
    bool recovery_scan = false;
    int npu_freq_mhz = 0;

    // Optional PN + MAVLink telemetry
    bool has_pn = false;
    std::string pn_phase = "IDLE";
    bool mavlink_connected = false;
    bool clock_locked = false;
    double pn_a_lat = 0.0;
    double pn_a_lon = 0.0;
    double pn_a_z = 0.0;
    double pn_t_go = 30.0;
    double pn_roll_deg = 0.0;
    double pn_pitch_deg = 0.0;
    double pn_thrust = 0.0;
};

struct RoiRequest {
    double nx = 0.0;
    double ny = 0.0;
    double nw = 0.0;
    double nh = 0.0;
};

class MjpegServer {
public:
    using RoiCallback = std::function<void(const RoiRequest&)>;
    using StopCallback = std::function<void()>;

    MjpegServer(std::string host = "0.0.0.0", int port = 17833, int jpeg_quality = 78);
    ~MjpegServer();

    void set_callbacks(RoiCallback on_roi, StopCallback on_stop);
    bool start();
    void stop();

    // Non-blocking publish of newest BGR frame (encoded asynchronously via libturbojpeg).
    void publish_bgr(const uint8_t* bgr, int width, int height, const PreviewStatus& status);
    // Update /status telemetry without converting or encoding a full BGR frame (zero overhead when idle).
    void publish_status(const PreviewStatus& status);
    bool has_clients() const { return active_mjpeg_clients_.load(std::memory_order_relaxed) > 0; }

private:
    void accept_loop();
    void encoder_loop();
    void handle_client(int client_fd);
    void stream_mjpeg(int client_fd);
    std::string build_status_json();
    bool encode_bgr_to_jpeg(const uint8_t* bgr, int w, int h, std::vector<uint8_t>& out_jpeg);

    std::string host_;
    int port_;
    int quality_;
    RoiCallback on_roi_;
    StopCallback on_stop_;

    int listen_fd_ = -1;
    std::atomic<bool> running_{false};
    std::atomic<int> active_mjpeg_clients_{0};
    std::thread accept_thread_;
    std::thread encoder_thread_;

    // Input slot (latest-frame wins)
    std::mutex in_mu_;
    std::condition_variable in_cv_;
    std::vector<uint8_t> pending_bgr_;
    int pending_w_ = 0;
    int pending_h_ = 0;
    PreviewStatus pending_status_;
    bool has_pending_ = false;

    // Output JPEG packet
    std::mutex out_mu_;
    std::condition_variable out_cv_;
    std::vector<uint8_t> latest_jpeg_;
    uint64_t frame_seq_ = 0;
    std::deque<double> frame_times_;
    PreviewStatus latest_status_;

    // Dynamically loaded libturbojpeg handles
    void* tj_dl_ = nullptr;
    void* tj_handle_ = nullptr;
    using TjInitFn = void* (*)();
    using TjCompress2Fn = int (*)(void*, const unsigned char*, int, int, int, int,
                                  unsigned char**, unsigned long*, int, int, int);
    using TjFreeFn = void (*)(unsigned char*);
    using TjDestroyFn = int (*)(void*);
    TjCompress2Fn tj_compress2_ = nullptr;
    TjFreeFn tj_free_ = nullptr;
    TjDestroyFn tj_destroy_ = nullptr;
};

}  // namespace lt

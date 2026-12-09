#pragma once

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "attitude_sync.hpp"
#include "clock_sync.hpp"

namespace lt {

// Standard MAVLink message IDs & ArduCopter custom flight modes.
namespace mav {
constexpr uint32_t kMsgHeartbeat = 0;
constexpr uint32_t kMsgSetMode = 11;
constexpr uint32_t kMsgParamRequestRead = 20;
constexpr uint32_t kMsgParamValue = 22;
constexpr uint32_t kMsgParamSet = 23;
constexpr uint32_t kMsgAttitude = 30;
constexpr uint32_t kMsgGlobalPositionInt = 33;
constexpr uint32_t kMsgCommandLong = 76;
constexpr uint32_t kMsgSetAttitudeTarget = 82;
constexpr uint32_t kMsgTimesync = 111;

constexpr uint8_t kMavAutopilotInvalid = 8;
constexpr uint8_t kMavModeFlagCustomModeEnabled = 1;
constexpr uint8_t kMavModeFlagSafetyArmed = 128;
constexpr uint8_t kMavParamTypeInt32 = 6;
constexpr uint16_t kMavCmdSetMessageInterval = 511;

// ArduCopter custom mode IDs
constexpr uint32_t kCopterModeAltHold = 2;
constexpr uint32_t kCopterModeGuidedNoGps = 20;

// MAVLink X.25 CRC-16-MCRF4XX
inline void crc_accumulate(uint8_t b, uint16_t& crc) {
    uint8_t tmp = b ^ static_cast<uint8_t>(crc & 0xFFu);
    tmp ^= static_cast<uint8_t>(tmp << 4);
    crc = static_cast<uint16_t>((crc >> 8) ^ (static_cast<uint16_t>(tmp) << 8) ^
                                (static_cast<uint16_t>(tmp) << 3) ^ (tmp >> 4));
}

inline uint8_t crc_extra_for(uint32_t msg_id) {
    switch (msg_id) {
        case kMsgHeartbeat: return 50;
        case kMsgSetMode: return 89;
        case kMsgParamRequestRead: return 214;
        case kMsgParamValue: return 220;
        case kMsgParamSet: return 168;
        case kMsgAttitude: return 39;
        case kMsgGlobalPositionInt: return 104;
        case kMsgCommandLong: return 152;
        case kMsgSetAttitudeTarget: return 49;
        case kMsgTimesync: return 34;
        default: return 0;
    }
}
}  // namespace mav

struct MavlinkTelemetrySnapshot {
    bool connected = false;
    bool clock_locked = false;
    bool armed = false;
    uint8_t target_system = 0;
    uint8_t target_component = 0;
    uint32_t current_mode_id = 0;
    bool has_mode_id = false;
    double relative_alt_m = 0.0;
    bool has_alt = false;
    double clock_offset_s = 0.0;
    double clock_uncertainty_s = 0.0;
    uint64_t rx_packets = 0;
    uint64_t tx_packets = 0;
    uint64_t crc_errors = 0;
};

// Zero-dependency native C++17 MAVLink v1/v2 UART reader + MAVLink v1 writer.
// Exact behavioral port of lighttrack_control/infrastructure/mavlink.py.
class MavlinkUart {
public:
    using ImuCallback = std::function<void(double ts, const AttitudeSample& att, bool clock_sync, int clock_epoch)>;
    using ModeCallback = std::function<void(double ts, uint32_t mode_id)>;
    using TimeSyncResetCallback = std::function<void(double ts)>;
    using TxHook = std::function<void(const uint8_t* data, size_t len)>;

    explicit MavlinkUart(AttitudeSynchronizer& synchronizer);
    ~MavlinkUart();

    MavlinkUart(const MavlinkUart&) = delete;
    MavlinkUart& operator=(const MavlinkUart&) = delete;

    bool start(const std::string& device, int baud = 921600);
    void stop();
    bool is_running() const { return running_.load(); }

    void set_imu_callback(ImuCallback cb) { imu_cb_ = std::move(cb); }
    void set_mode_callback(ModeCallback cb) { mode_cb_ = std::move(cb); }
    void set_timesync_reset_callback(TimeSyncResetCallback cb) { timesync_reset_cb_ = std::move(cb); }
    void set_tx_hook(TxHook hook) { tx_hook_ = std::move(hook); }

    // Synchronous / thread-safe FCU command primitives.
    bool request_hover_throttle(double& out_hover, int attempts = 15, double timeout_per_attempt_s = 0.5);
    bool set_mode_confirmed(uint32_t mode_id, int attempts = 3, double timeout_per_attempt_s = 1.0);
    bool set_guid_options_async(int32_t options);
    bool set_guid_options_confirmed(int32_t options, int attempts = 3, double timeout_per_attempt_s = 0.8);
    bool guid_options_confirmed(int32_t expected) const;

    bool send_attitude_target(const std::array<float, 4>& q,
                              uint8_t type_mask,
                              float roll_rate,
                              float pitch_rate,
                              float yaw_rate,
                              float thrust);
    bool send_timesync(int64_t tc1, int64_t ts1);
    bool send_set_message_interval(uint32_t msg_id, float interval_us);

    MavlinkTelemetrySnapshot telemetry() const;
    AttitudeSynchronizer& synchronizer() { return sync_; }
    const AttitudeSynchronizer& synchronizer() const { return sync_; }

    // Exposed for deterministic unit testing without physical serial hardware.
    void feed_rx_bytes(const uint8_t* data, size_t len, double now_s);
    std::vector<uint8_t> build_v1_packet(uint32_t msg_id, const uint8_t* payload, uint8_t len,
                                         uint8_t src_sys = 255, uint8_t src_comp = 190);

private:
    bool open_serial(const std::string& device, int baud);
    void rx_loop();
    bool write_packet(uint32_t msg_id, const uint8_t* payload, uint8_t len);
    void send_param_request_read(const char* name);
    void send_param_set_int32(const char* name, int32_t value);
    void send_set_mode_raw(uint32_t custom_mode);

    void handle_frame(uint32_t msg_id, uint8_t src_sys, uint8_t src_comp,
                      const uint8_t* payload, uint8_t payload_len, double now_s);
    bool learn_autopilot(uint8_t src_sys, uint8_t src_comp, uint8_t autopilot);
    bool from_autopilot(uint8_t src_sys, uint8_t src_comp) const;
    void update_sync_status(double now_s);
    void maybe_request_timesync(double now_s);

    AttitudeSynchronizer& sync_;
    ClockSync clock_sync_;
    int clock_generation_ = 0;

    int fd_ = -1;
    std::atomic<bool> running_{false};
    std::thread rx_thread_;

    mutable std::mutex state_mu_;
    std::condition_variable state_cv_;
    std::mutex tx_mu_;
    uint8_t tx_seq_ = 0;

    uint8_t target_sys_ = 0;
    uint8_t target_comp_ = 0;
    bool initialized_ = false;
    bool armed_ = false;
    bool has_mode_id_ = false;
    uint32_t current_mode_id_ = 0;
    bool has_alt_ = false;
    double relative_alt_m_ = 0.0;

    bool has_hover_thr_ = false;
    double hover_thr_ = 0.45;
    uint64_t hover_thr_seq_ = 0;

    bool has_desired_guid_opt_ = false;
    int32_t desired_guid_opt_ = 0;
    bool has_confirmed_guid_opt_ = false;
    int32_t confirmed_guid_opt_ = 0;
    uint64_t guid_opt_seq_ = 0;

    double last_timesync_req_ = -1e9;
    double last_stream_req_ = -1e9;

    uint64_t rx_packets_ = 0;
    uint64_t tx_packets_ = 0;
    uint64_t crc_errors_ = 0;

    // Streaming parser state (handles both MAVLink v1 0xFE and v2 0xFD).
    enum class ParseState {
        IDLE,
        V1_LEN, V1_SEQ, V1_SYS, V1_COMP, V1_MSGID, V1_PAYLOAD, V1_CRC1, V1_CRC2,
        V2_LEN, V2_INC, V2_CMP, V2_SEQ, V2_SYS, V2_COMP, V2_MSG0, V2_MSG1, V2_MSG2,
        V2_PAYLOAD, V2_CRC1, V2_CRC2, V2_SIG
    };
    ParseState pstate_ = ParseState::IDLE;
    uint8_t p_len_ = 0;
    uint8_t p_inc_flags_ = 0;
    uint8_t p_sys_ = 0;
    uint8_t p_comp_ = 0;
    uint32_t p_msgid_ = 0;
    uint8_t p_idx_ = 0;
    uint8_t p_sig_left_ = 0;
    uint16_t p_crc_ = 0xFFFFu;
    uint8_t p_crc_lo_ = 0;
    std::array<uint8_t, 255> p_buf_{};

    ImuCallback imu_cb_;
    ModeCallback mode_cb_;
    TimeSyncResetCallback timesync_reset_cb_;
    TxHook tx_hook_;
};

}  // namespace lt

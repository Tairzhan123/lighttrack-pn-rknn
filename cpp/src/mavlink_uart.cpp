#include "mavlink_uart.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>

#include <fcntl.h>
#include <poll.h>
#include <termios.h>
#include <unistd.h>

namespace lt {

namespace {

double monotonic_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

template <typename T>
T read_le(const uint8_t* p) {
    T v{};
    std::memcpy(&v, p, sizeof(T));
    return v;
}

template <typename T>
void write_le(uint8_t* p, T v) {
    std::memcpy(p, &v, sizeof(T));
}

speed_t baud_to_speed(int baud) {
    switch (baud) {
        case 57600: return B57600;
        case 115200: return B115200;
        case 230400: return B230400;
#ifdef B460800
        case 460800: return B460800;
#endif
#ifdef B500000
        case 500000: return B500000;
#endif
#ifdef B921600
        case 921600: return B921600;
#endif
#ifdef B1000000
        case 1000000: return B1000000;
#endif
#ifdef B1500000
        case 1500000: return B1500000;
#endif
        default: return B115200;
    }
}

}  // namespace

MavlinkUart::MavlinkUart(AttitudeSynchronizer& synchronizer) : sync_(synchronizer) {
    sync_.reset(false);
    clock_generation_ = clock_sync_.generation();
}

MavlinkUart::~MavlinkUart() {
    stop();
}

bool MavlinkUart::open_serial(const std::string& device, int baud) {
    fd_ = ::open(device.c_str(), O_RDWR | O_NOCTTY | O_NONBLOCK);
    if (fd_ < 0) {
        std::fprintf(stderr, "[MAVLink] Failed to open %s: %s\n", device.c_str(), std::strerror(errno));
        return false;
    }

    termios tio{};
    if (::tcgetattr(fd_, &tio) != 0) {
        std::fprintf(stderr, "[MAVLink] tcgetattr(%s) failed: %s\n", device.c_str(), std::strerror(errno));
        ::close(fd_);
        fd_ = -1;
        return false;
    }
    ::cfmakeraw(&tio);
    tio.c_cflag |= (CLOCAL | CREAD);
    tio.c_cflag &= ~CRTSCTS;
    tio.c_cc[VMIN] = 0;
    tio.c_cc[VTIME] = 0;

    const speed_t spd = baud_to_speed(baud);
    ::cfsetispeed(&tio, spd);
    ::cfsetospeed(&tio, spd);
    if (::tcsetattr(fd_, TCSANOW, &tio) != 0) {
        std::fprintf(stderr, "[MAVLink] tcsetattr(%s, %d) failed: %s\n", device.c_str(), baud, std::strerror(errno));
        ::close(fd_);
        fd_ = -1;
        return false;
    }
    ::tcflush(fd_, TCIOFLUSH);
    std::fprintf(stderr, "[MAVLink] Opened %s @ %d baud (8N1 raw)\n", device.c_str(), baud);
    return true;
}

bool MavlinkUart::start(const std::string& device, int baud) {
    stop();
    if (!open_serial(device, baud)) return false;
    sync_.reset(false);
    clock_sync_.reset();
    clock_generation_ = clock_sync_.generation();
    running_.store(true);
    rx_thread_ = std::thread(&MavlinkUart::rx_loop, this);
    return true;
}

void MavlinkUart::stop() {
    running_.store(false);
    state_cv_.notify_all();
    if (rx_thread_.joinable()) rx_thread_.join();
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
}

std::vector<uint8_t> MavlinkUart::build_v1_packet(uint32_t msg_id, const uint8_t* payload, uint8_t len,
                                                  uint8_t src_sys, uint8_t src_comp) {
    std::vector<uint8_t> pkt(static_cast<size_t>(len) + 8u);
    pkt[0] = 0xFEu;
    pkt[1] = len;
    {
        std::lock_guard<std::mutex> lk(tx_mu_);
        pkt[2] = tx_seq_++;
    }
    pkt[3] = src_sys;
    pkt[4] = src_comp;
    pkt[5] = static_cast<uint8_t>(msg_id & 0xFFu);
    if (len > 0 && payload) {
        std::memcpy(pkt.data() + 6, payload, len);
    }
    uint16_t crc = 0xFFFFu;
    for (size_t i = 1; i < static_cast<size_t>(len) + 6u; ++i) {
        mav::crc_accumulate(pkt[i], crc);
    }
    mav::crc_accumulate(mav::crc_extra_for(msg_id), crc);
    pkt[6u + len] = static_cast<uint8_t>(crc & 0xFFu);
    pkt[7u + len] = static_cast<uint8_t>((crc >> 8) & 0xFFu);
    return pkt;
}

bool MavlinkUart::write_packet(uint32_t msg_id, const uint8_t* payload, uint8_t len) {
    const auto pkt = build_v1_packet(msg_id, payload, len);
    if (tx_hook_) {
        tx_hook_(pkt.data(), pkt.size());
        std::lock_guard<std::mutex> lk(state_mu_);
        ++tx_packets_;
        return true;
    }
    if (fd_ < 0) return false;
    std::lock_guard<std::mutex> lk(tx_mu_);
    size_t sent = 0;
    while (sent < pkt.size()) {
        const ssize_t n = ::write(fd_, pkt.data() + sent, pkt.size() - sent);
        if (n > 0) {
            sent += static_cast<size_t>(n);
        } else if (n < 0 && (errno == EAGAIN || errno == EINTR)) {
            pollfd pfd{fd_, POLLOUT, 0};
            if (::poll(&pfd, 1, 20) <= 0) return false;
        } else {
            return false;
        }
    }
    {
        std::lock_guard<std::mutex> slk(state_mu_);
        ++tx_packets_;
    }
    return true;
}

void MavlinkUart::send_param_request_read(const char* name) {
    uint8_t tsys = 0, tcomp = 0;
    {
        std::lock_guard<std::mutex> lk(state_mu_);
        tsys = target_sys_;
        tcomp = target_comp_;
    }
    uint8_t pl[20]{};
    write_le<int16_t>(pl + 0, -1);
    pl[2] = tsys;
    pl[3] = tcomp;
    const size_t n = std::min<size_t>(16, std::strlen(name));
    std::memcpy(pl + 4, name, n);
    write_packet(mav::kMsgParamRequestRead, pl, 20);
}

void MavlinkUart::send_param_set_int32(const char* name, int32_t value) {
    uint8_t tsys = 0, tcomp = 0;
    {
        std::lock_guard<std::mutex> lk(state_mu_);
        tsys = target_sys_;
        tcomp = target_comp_;
    }
    // ArduPilot PARAM_SET sends integer params as float value (matching pymavlink param_set_send).
    uint8_t pl[23]{};
    write_le<float>(pl + 0, static_cast<float>(value));
    pl[4] = tsys;
    pl[5] = tcomp;
    const size_t n = std::min<size_t>(16, std::strlen(name));
    std::memcpy(pl + 6, name, n);
    pl[22] = mav::kMavParamTypeInt32;
    write_packet(mav::kMsgParamSet, pl, 23);
}

void MavlinkUart::send_set_mode_raw(uint32_t custom_mode) {
    uint8_t tsys = 0;
    {
        std::lock_guard<std::mutex> lk(state_mu_);
        tsys = target_sys_;
    }
    uint8_t pl[6]{};
    write_le<uint32_t>(pl + 0, custom_mode);
    pl[4] = tsys;
    pl[5] = mav::kMavModeFlagCustomModeEnabled;
    write_packet(mav::kMsgSetMode, pl, 6);
}

bool MavlinkUart::send_timesync(int64_t tc1, int64_t ts1) {
    uint8_t pl[16]{};
    write_le<int64_t>(pl + 0, tc1);
    write_le<int64_t>(pl + 8, ts1);
    return write_packet(mav::kMsgTimesync, pl, 16);
}

bool MavlinkUart::send_set_message_interval(uint32_t msg_id, float interval_us) {
    uint8_t tsys = 0, tcomp = 0;
    {
        std::lock_guard<std::mutex> lk(state_mu_);
        tsys = target_sys_;
        tcomp = target_comp_;
    }
    if (tsys == 0) return false;
    uint8_t pl[33]{};
    write_le<float>(pl + 0, static_cast<float>(msg_id));
    write_le<float>(pl + 4, interval_us);
    // param3..7 = 0
    write_le<uint16_t>(pl + 28, mav::kMavCmdSetMessageInterval);
    pl[30] = tsys;
    pl[31] = tcomp;
    pl[32] = 0;  // confirmation
    return write_packet(mav::kMsgCommandLong, pl, 33);
}

bool MavlinkUart::send_attitude_target(const std::array<float, 4>& q,
                                       uint8_t type_mask,
                                       float roll_rate,
                                       float pitch_rate,
                                       float yaw_rate,
                                       float thrust) {
    uint8_t tsys = 0, tcomp = 0;
    {
        std::lock_guard<std::mutex> lk(state_mu_);
        tsys = target_sys_;
        tcomp = target_comp_;
    }
    uint8_t pl[39]{};
    write_le<uint32_t>(pl + 0, 0u);  // time_boot_ms = 0 (matches mavlink.py send_attitude_target_n)
    write_le<float>(pl + 4, q[0]);
    write_le<float>(pl + 8, q[1]);
    write_le<float>(pl + 12, q[2]);
    write_le<float>(pl + 16, q[3]);
    write_le<float>(pl + 20, roll_rate);
    write_le<float>(pl + 24, pitch_rate);
    write_le<float>(pl + 28, yaw_rate);
    write_le<float>(pl + 32, thrust);
    pl[36] = tsys;
    pl[37] = tcomp;
    pl[38] = type_mask;
    return write_packet(mav::kMsgSetAttitudeTarget, pl, 39);
}

bool MavlinkUart::request_hover_throttle(double& out_hover, int attempts, double timeout_per_attempt_s) {
    uint64_t seen_seq = 0;
    {
        std::lock_guard<std::mutex> lk(state_mu_);
        seen_seq = hover_thr_seq_;
    }
    for (int i = 0; i < attempts; ++i) {
        send_param_request_read("MOT_THST_HOVER");
        std::unique_lock<std::mutex> lk(state_mu_);
        const auto dur = std::chrono::duration<double>(timeout_per_attempt_s);
        if (state_cv_.wait_for(lk, dur, [&] {
                return hover_thr_seq_ != seen_seq && has_hover_thr_ && hover_thr_ > 0.0 && hover_thr_ <= 1.0;
            })) {
            out_hover = hover_thr_;
            return true;
        }
    }
    return false;
}

bool MavlinkUart::set_mode_confirmed(uint32_t mode_id, int attempts, double timeout_per_attempt_s) {
    for (int i = 0; i < attempts; ++i) {
        send_set_mode_raw(mode_id);
        std::unique_lock<std::mutex> lk(state_mu_);
        const auto dur = std::chrono::duration<double>(timeout_per_attempt_s);
        if (state_cv_.wait_for(lk, dur, [&] { return has_mode_id_ && current_mode_id_ == mode_id; })) {
            return true;
        }
    }
    return false;
}

bool MavlinkUart::set_guid_options_async(int32_t options) {
    {
        std::lock_guard<std::mutex> lk(state_mu_);
        desired_guid_opt_ = options;
        has_desired_guid_opt_ = true;
        has_confirmed_guid_opt_ = false;
    }
    send_param_set_int32("GUID_OPTIONS", options);
    send_param_request_read("GUID_OPTIONS");
    return true;
}

bool MavlinkUart::set_guid_options_confirmed(int32_t options, int attempts, double timeout_per_attempt_s) {
    for (int i = 0; i < attempts; ++i) {
        set_guid_options_async(options);
        std::unique_lock<std::mutex> lk(state_mu_);
        const auto dur = std::chrono::duration<double>(timeout_per_attempt_s);
        if (state_cv_.wait_for(lk, dur, [&] {
                return has_desired_guid_opt_ && desired_guid_opt_ == options &&
                       has_confirmed_guid_opt_ && confirmed_guid_opt_ == options;
            })) {
            return true;
        }
    }
    return false;
}

bool MavlinkUart::guid_options_confirmed(int32_t expected) const {
    std::lock_guard<std::mutex> lk(state_mu_);
    return has_desired_guid_opt_ && desired_guid_opt_ == expected &&
           has_confirmed_guid_opt_ && confirmed_guid_opt_ == expected;
}

MavlinkTelemetrySnapshot MavlinkUart::telemetry() const {
    const double now = monotonic_s();
    std::lock_guard<std::mutex> lk(state_mu_);
    MavlinkTelemetrySnapshot s{};
    s.connected = initialized_;
    s.clock_locked = clock_sync_.locked(now);
    s.armed = armed_;
    s.target_system = target_sys_;
    s.target_component = target_comp_;
    s.current_mode_id = current_mode_id_;
    s.has_mode_id = has_mode_id_;
    s.relative_alt_m = relative_alt_m_;
    s.has_alt = has_alt_;
    s.clock_offset_s = clock_sync_.has_offset() ? clock_sync_.offset() : 0.0;
    s.clock_uncertainty_s = clock_sync_.has_uncertainty() ? clock_sync_.uncertainty() : 0.0;
    s.rx_packets = rx_packets_;
    s.tx_packets = tx_packets_;
    s.crc_errors = crc_errors_;
    return s;
}

bool MavlinkUart::learn_autopilot(uint8_t src_sys, uint8_t src_comp, uint8_t autopilot) {
    if (src_sys == 0 || src_comp == 0 || autopilot == mav::kMavAutopilotInvalid) return false;
    if (target_sys_ != 0 && (target_sys_ != src_sys || target_comp_ != src_comp)) return false;
    if (target_sys_ == 0) {
        target_sys_ = src_sys;
        target_comp_ = src_comp;
        std::fprintf(stderr, "[MAVLink] Autopilot identified: sys=%u comp=%u\n", src_sys, src_comp);
    }
    return true;
}

bool MavlinkUart::from_autopilot(uint8_t src_sys, uint8_t src_comp) const {
    return target_sys_ != 0 && src_sys == target_sys_ && src_comp == target_comp_;
}

void MavlinkUart::update_sync_status(double now_s) {
    bool fire_reset = false;
    {
        std::lock_guard<std::mutex> lk(state_mu_);
        if (clock_sync_.has_last_reply() && (now_s - clock_sync_.last_reply()) > ClockSync::kMaxAge) {
            clock_sync_.invalidate();
        }
        const bool locked = clock_sync_.locked(now_s);
        if (clock_sync_.has_uncertainty()) {
            sync_.set_time_uncertainty(clock_sync_.uncertainty());
        }
        const bool changed_epoch = (clock_generation_ != clock_sync_.generation());
        if (changed_epoch || locked != sync_.is_synchronized()) {
            clock_generation_ = clock_sync_.generation();
            sync_.reset(locked);
            fire_reset = true;
            std::fprintf(stderr, "[MAVLink] FCU TIMESYNC %s (offset=%.4fs rtt=%.2fms)\n",
                         locked ? "LOCKED" : "UNAVAILABLE",
                         clock_sync_.offset(), clock_sync_.last_rtt() * 1000.0);
        }
    }
    if (fire_reset && timesync_reset_cb_) {
        timesync_reset_cb_(now_s);
    }
}

void MavlinkUart::maybe_request_timesync(double now_s) {
    int64_t token = 0;
    bool should_send = false;
    {
        std::lock_guard<std::mutex> lk(state_mu_);
        if (target_sys_ != 0) {
            const double interval = clock_sync_.locked(now_s) ? 0.5 : 0.1;
            if (now_s - last_timesync_req_ >= interval) {
                token = clock_sync_.request(now_s);
                last_timesync_req_ = now_s;
                should_send = true;
            }
        }
    }
    if (should_send) {
        send_timesync(0, token);
    }
}

void MavlinkUart::handle_frame(uint32_t msg_id, uint8_t src_sys, uint8_t src_comp,
                               const uint8_t* payload, uint8_t payload_len, double now_s) {
    // Expand v2 zero-truncated payload to full 255-byte zeroed buffer for safe decoding.
    std::array<uint8_t, 255> full{};
    if (payload_len > 0) std::memcpy(full.data(), payload, payload_len);
    const uint8_t* p = full.data();

    if (msg_id == mav::kMsgHeartbeat) {
        const uint32_t custom_mode = read_le<uint32_t>(p + 0);
        const uint8_t autopilot = p[5];
        const uint8_t base_mode = p[6];
        bool is_ap = false;
        {
            std::lock_guard<std::mutex> lk(state_mu_);
            is_ap = learn_autopilot(src_sys, src_comp, autopilot);
            if (is_ap) {
                armed_ = (base_mode & mav::kMavModeFlagSafetyArmed) != 0;
                current_mode_id_ = custom_mode;
                has_mode_id_ = true;
            }
        }
        if (is_ap) {
            state_cv_.notify_all();
            if (mode_cb_) mode_cb_(now_s, custom_mode);
        }
        return;
    }

    if (msg_id == mav::kMsgParamValue) {
        const float val = read_le<float>(p + 0);
        char name[17]{};
        std::memcpy(name, p + 8, 16);
        name[16] = '\0';
        bool notify = false;
        {
            std::lock_guard<std::mutex> lk(state_mu_);
            if (from_autopilot(src_sys, src_comp) && std::isfinite(val)) {
                if (std::strcmp(name, "MOT_THST_HOVER") == 0) {
                    hover_thr_ = static_cast<double>(val);
                    has_hover_thr_ = true;
                    ++hover_thr_seq_;
                    notify = true;
                } else if (std::strcmp(name, "GUID_OPTIONS") == 0) {
                    confirmed_guid_opt_ = static_cast<int32_t>(std::lround(val));
                    has_confirmed_guid_opt_ = true;
                    ++guid_opt_seq_;
                    notify = true;
                }
            }
        }
        if (notify) state_cv_.notify_all();
        return;
    }

    if (msg_id == mav::kMsgTimesync) {
        bool ap_ok = false;
        {
            std::lock_guard<std::mutex> lk(state_mu_);
            ap_ok = from_autopilot(src_sys, src_comp);
        }
        if (!ap_ok) return;
        const int64_t tc1 = read_le<int64_t>(p + 0);
        const int64_t ts1 = read_le<int64_t>(p + 8);
        if (tc1 == 0) {
            send_timesync(static_cast<int64_t>(now_s * 1e9), ts1);
        } else {
            {
                std::lock_guard<std::mutex> lk(state_mu_);
                clock_sync_.observe(ts1, tc1, now_s);
            }
            update_sync_status(now_s);
        }
        return;
    }

    if (msg_id == mav::kMsgAttitude) {
        AttitudeSample att{};
        const uint32_t boot_ms = read_le<uint32_t>(p + 0);
        att.roll = read_le<float>(p + 4);
        att.pitch = read_le<float>(p + 8);
        att.yaw = read_le<float>(p + 12);
        att.rollspeed = read_le<float>(p + 16);
        att.pitchspeed = read_le<float>(p + 20);
        att.yawspeed = read_le<float>(p + 24);
        if (!att.is_finite()) return;

        std::optional<double> mapped_ts;
        {
            std::lock_guard<std::mutex> lk(state_mu_);
            if (!from_autopilot(src_sys, src_comp)) return;
            if (!initialized_) {
                initialized_ = true;
                std::fprintf(stderr, "[MAVLink] Telemetry live (ATTITUDE stream active)\n");
            }
            const auto boot_s = clock_sync_.boot_seconds(boot_ms, now_s, true);
            mapped_ts = clock_sync_.map_time(boot_s, now_s);
        }
        update_sync_status(now_s);

        const bool trusted = mapped_ts.has_value();
        if (!trusted && sync_.is_synchronized()) return;
        const double ts = trusted ? *mapped_ts : now_s;
        if (!sync_.add_sample(ts, att)) return;
        if (imu_cb_) imu_cb_(ts, att, trusted, sync_.epoch());
        return;
    }

    if (msg_id == mav::kMsgGlobalPositionInt) {
        const int32_t rel_alt_mm = read_le<int32_t>(p + 16);
        std::lock_guard<std::mutex> lk(state_mu_);
        if (from_autopilot(src_sys, src_comp)) {
            relative_alt_m_ = static_cast<double>(rel_alt_mm) * 0.001;
            has_alt_ = true;
        }
        return;
    }
}

void MavlinkUart::feed_rx_bytes(const uint8_t* data, size_t len, double now_s) {
    for (size_t i = 0; i < len; ++i) {
        const uint8_t b = data[i];
        switch (pstate_) {
            case ParseState::IDLE:
                if (b == 0xFEu) {
                    p_crc_ = 0xFFFFu;
                    pstate_ = ParseState::V1_LEN;
                } else if (b == 0xFDu) {
                    p_crc_ = 0xFFFFu;
                    pstate_ = ParseState::V2_LEN;
                }
                break;

            // --- MAVLink v1 ---
            case ParseState::V1_LEN:
                p_len_ = b;
                mav::crc_accumulate(b, p_crc_);
                pstate_ = ParseState::V1_SEQ;
                break;
            case ParseState::V1_SEQ:
                mav::crc_accumulate(b, p_crc_);
                pstate_ = ParseState::V1_SYS;
                break;
            case ParseState::V1_SYS:
                p_sys_ = b;
                mav::crc_accumulate(b, p_crc_);
                pstate_ = ParseState::V1_COMP;
                break;
            case ParseState::V1_COMP:
                p_comp_ = b;
                mav::crc_accumulate(b, p_crc_);
                pstate_ = ParseState::V1_MSGID;
                break;
            case ParseState::V1_MSGID:
                p_msgid_ = b;
                mav::crc_accumulate(b, p_crc_);
                p_idx_ = 0;
                pstate_ = (p_len_ > 0) ? ParseState::V1_PAYLOAD : ParseState::V1_CRC1;
                break;
            case ParseState::V1_PAYLOAD:
                p_buf_[p_idx_++] = b;
                mav::crc_accumulate(b, p_crc_);
                if (p_idx_ >= p_len_) pstate_ = ParseState::V1_CRC1;
                break;
            case ParseState::V1_CRC1:
                p_crc_lo_ = b;
                pstate_ = ParseState::V1_CRC2;
                break;
            case ParseState::V1_CRC2: {
                const uint8_t extra = mav::crc_extra_for(p_msgid_);
                if (extra != 0) {
                    mav::crc_accumulate(extra, p_crc_);
                    const uint16_t rx_crc = static_cast<uint16_t>(p_crc_lo_) | (static_cast<uint16_t>(b) << 8);
                    if (rx_crc == p_crc_) {
                        {
                            std::lock_guard<std::mutex> lk(state_mu_);
                            ++rx_packets_;
                        }
                        handle_frame(p_msgid_, p_sys_, p_comp_, p_buf_.data(), p_len_, now_s);
                    } else {
                        std::lock_guard<std::mutex> lk(state_mu_);
                        ++crc_errors_;
                    }
                }
                pstate_ = ParseState::IDLE;
                break;
            }

            // --- MAVLink v2 ---
            case ParseState::V2_LEN:
                p_len_ = b;
                mav::crc_accumulate(b, p_crc_);
                pstate_ = ParseState::V2_INC;
                break;
            case ParseState::V2_INC:
                p_inc_flags_ = b;
                mav::crc_accumulate(b, p_crc_);
                pstate_ = ParseState::V2_CMP;
                break;
            case ParseState::V2_CMP:
                mav::crc_accumulate(b, p_crc_);
                pstate_ = ParseState::V2_SEQ;
                break;
            case ParseState::V2_SEQ:
                mav::crc_accumulate(b, p_crc_);
                pstate_ = ParseState::V2_SYS;
                break;
            case ParseState::V2_SYS:
                p_sys_ = b;
                mav::crc_accumulate(b, p_crc_);
                pstate_ = ParseState::V2_COMP;
                break;
            case ParseState::V2_COMP:
                p_comp_ = b;
                mav::crc_accumulate(b, p_crc_);
                pstate_ = ParseState::V2_MSG0;
                break;
            case ParseState::V2_MSG0:
                p_msgid_ = b;
                mav::crc_accumulate(b, p_crc_);
                pstate_ = ParseState::V2_MSG1;
                break;
            case ParseState::V2_MSG1:
                p_msgid_ |= static_cast<uint32_t>(b) << 8;
                mav::crc_accumulate(b, p_crc_);
                pstate_ = ParseState::V2_MSG2;
                break;
            case ParseState::V2_MSG2:
                p_msgid_ |= static_cast<uint32_t>(b) << 16;
                mav::crc_accumulate(b, p_crc_);
                p_idx_ = 0;
                pstate_ = (p_len_ > 0) ? ParseState::V2_PAYLOAD : ParseState::V2_CRC1;
                break;
            case ParseState::V2_PAYLOAD:
                p_buf_[p_idx_++] = b;
                mav::crc_accumulate(b, p_crc_);
                if (p_idx_ >= p_len_) pstate_ = ParseState::V2_CRC1;
                break;
            case ParseState::V2_CRC1:
                p_crc_lo_ = b;
                pstate_ = ParseState::V2_CRC2;
                break;
            case ParseState::V2_CRC2: {
                const uint8_t extra = mav::crc_extra_for(p_msgid_);
                if (extra != 0) {
                    mav::crc_accumulate(extra, p_crc_);
                    const uint16_t rx_crc = static_cast<uint16_t>(p_crc_lo_) | (static_cast<uint16_t>(b) << 8);
                    if (rx_crc == p_crc_) {
                        {
                            std::lock_guard<std::mutex> lk(state_mu_);
                            ++rx_packets_;
                        }
                        handle_frame(p_msgid_, p_sys_, p_comp_, p_buf_.data(), p_len_, now_s);
                    } else {
                        std::lock_guard<std::mutex> lk(state_mu_);
                        ++crc_errors_;
                    }
                }
                if (p_inc_flags_ & 0x01u) {
                    p_sig_left_ = 13;
                    pstate_ = ParseState::V2_SIG;
                } else {
                    pstate_ = ParseState::IDLE;
                }
                break;
            }
            case ParseState::V2_SIG:
                if (--p_sig_left_ == 0) pstate_ = ParseState::IDLE;
                break;
        }
    }
}

void MavlinkUart::rx_loop() {
    uint8_t buf[512];
    while (running_.load()) {
        const double now = monotonic_s();
        maybe_request_timesync(now);
        update_sync_status(now);

        if (now - last_stream_req_ > 5.0) {
            bool has_ap = false;
            {
                std::lock_guard<std::mutex> lk(state_mu_);
                has_ap = (target_sys_ != 0);
            }
            if (has_ap) {
                send_set_message_interval(mav::kMsgAttitude, 10000.0f);           // 100 Hz
                send_set_message_interval(mav::kMsgGlobalPositionInt, 10000.0f);  // 100 Hz
                last_stream_req_ = now;
            }
        }

        pollfd pfd{fd_, POLLIN, 0};
        const int pr = ::poll(&pfd, 1, 5);
        if (pr > 0 && (pfd.revents & POLLIN)) {
            while (true) {
                const ssize_t n = ::read(fd_, buf, sizeof(buf));
                if (n <= 0) break;
                feed_rx_bytes(buf, static_cast<size_t>(n), monotonic_s());
            }
        }
    }
}

}  // namespace lt

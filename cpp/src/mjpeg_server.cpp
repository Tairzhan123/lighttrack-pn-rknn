#include "mjpeg_server.hpp"

#include <arpa/inet.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

namespace lt {

namespace {

constexpr int kTjpfBgr = 1;      // TJPF_BGR
constexpr int kTjsamp420 = 2;    // TJSAMP_420
constexpr int kTjflagFastdct = 2048;

double monotonic_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

const char* kHtmlPage = R"HTML(<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>RK3576 C++ LightTrack Preview</title>
<style>
  *{box-sizing:border-box}
  body{margin:0;background:#111;color:#eee;font:14px/1.4 system-ui,-apple-system,sans-serif}
  main{min-height:100vh;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:10px;padding:12px}
  .bar{display:flex;flex-wrap:wrap;align-items:center;gap:12px;width:min(96vw,1280px);justify-content:space-between}
  #status{margin:0;color:#d0d8e0;font-family:ui-monospace,SFMono-Regular,monospace}
  button{background:#2a3340;color:#fff;border:1px solid #445266;border-radius:6px;padding:6px 12px;cursor:pointer;font-size:13px}
  button:hover{background:#38465a}
  .stage{position:relative;display:inline-block;max-width:96vw;user-select:none;touch-action:none;background:#1d1d1d;border:1px solid #2b2b2b;border-radius:6px;overflow:hidden}
  #view{max-width:96vw;max-height:82vh;width:auto;height:auto;display:block;pointer-events:none}
  #overlay{position:absolute;inset:0;width:100%;height:100%;cursor:crosshair}
  .hint{margin:0;color:#8f9ba8;font-size:12px}
</style>
<main>
  <div class="bar">
    <p id="status">RK3576 C++ | LightTrack RKNN</p>
    <div><button id="resetBtn" type="button">Reset ROI</button></div>
  </div>
  <div class="stage">
    <img id="view" alt="Live stream">
    <canvas id="overlay"></canvas>
  </div>
  <p class="hint">Drag a rectangle on the video to initialize native C++ LightTrack on RK3576 NPU.</p>
</main>
<script>
const view=document.querySelector('#view'),canvas=document.querySelector('#overlay'),ctx=canvas.getContext('2d');
function restart(){view.src='/camera.mjpg?t='+Date.now()}
view.onerror=()=>setTimeout(restart,1000); restart();
let dragging=false,sx=0,sy=0,cx=0,cy=0;
function sync(){const r=view.getBoundingClientRect();if(r.width>0&&r.height>0&&(canvas.width!==Math.round(r.width)||canvas.height!==Math.round(r.height))){canvas.width=Math.round(r.width);canvas.height=Math.round(r.height);}}
function draw(){sync();ctx.clearRect(0,0,canvas.width,canvas.height);if(!dragging)return;const x=Math.min(sx,cx),y=Math.min(sy,cy),w=Math.abs(cx-sx),h=Math.abs(cy-sy);ctx.strokeStyle='#39ff6a';ctx.lineWidth=2;ctx.strokeRect(x,y,w,h);ctx.fillStyle='rgba(57,255,106,0.14)';ctx.fillRect(x,y,w,h);}
function rel(e){const r=canvas.getBoundingClientRect();return [Math.max(0,Math.min(r.width,e.clientX-r.left)),Math.max(0,Math.min(r.height,e.clientY-r.top))];}
canvas.addEventListener('pointerdown',e=>{sync();[sx,sy]=rel(e);cx=sx;cy=sy;dragging=true;canvas.setPointerCapture(e.pointerId);draw();});
canvas.addEventListener('pointermove',e=>{if(!dragging)return;[cx,cy]=rel(e);draw();});
canvas.addEventListener('pointerup',async e=>{if(!dragging)return;dragging=false;[cx,cy]=rel(e);const w=Math.abs(cx-sx),h=Math.abs(cy-sy),x=Math.min(sx,cx),y=Math.min(sy,cy);ctx.clearRect(0,0,canvas.width,canvas.height);if(w>=10&&h>=10&&canvas.width>0&&canvas.height>0){try{await fetch('/roi',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({nx:x/canvas.width,ny:y/canvas.height,nw:w/canvas.width,nh:h/canvas.height})});}catch{}}});
document.querySelector('#resetBtn').addEventListener('click',async()=>{try{await fetch('/stop',{method:'POST'});}catch{}});
setInterval(async()=>{try{
  const d=await (await fetch('/status',{cache:'no-store'})).json();
  const sc=d.score!==null?' | cls: '+Number(d.score).toFixed(2):'';
  const sp=d.peak_separation!==null?' | sep: '+Number(d.peak_separation).toFixed(2):'';
  const tp=d.active_template_index!==null?' | tpl: '+(d.active_template_index===0?'init':'ema'):'';
  const rc=d.recovery_scan?' | SPIRAL':'';
  const ms=d.track_ms!==null?' | track: '+Number(d.track_ms).toFixed(1)+'ms (NPU '+Number(d.rknn_ms).toFixed(1)+'ms)':'';
  const pn=d.pn?' | PN:'+d.pn.phase+' R:'+Number(d.pn.roll_deg).toFixed(1)+'° P:'+Number(d.pn.pitch_deg).toFixed(1)+'° THR:'+Number(d.pn.thrust).toFixed(2)+' tgo:'+Number(d.pn.t_go).toFixed(1)+'s':'';
  const hz=d.npu_freq_mhz?' | NPU '+d.npu_freq_mhz+'MHz':'';
  document.querySelector('#status').textContent='RK3576 C++ | FPS: '+d.fps+' | '+d.state+rc+sc+sp+tp+ms+pn+hz;
}catch{}},400);
</script></html>)HTML";

bool send_all(int fd, const void* data, size_t len) {
    const char* p = static_cast<const char*>(data);
    while (len > 0) {
        const ssize_t n = ::send(fd, p, len, MSG_NOSIGNAL);
        if (n <= 0) return false;
        p += n;
        len -= static_cast<size_t>(n);
    }
    return true;
}

bool parse_json_double(const std::string& body, const char* key, double& out) {
    const std::string needle = std::string("\"") + key + "\"";
    const size_t pos = body.find(needle);
    if (pos == std::string::npos) return false;
    const size_t colon = body.find(':', pos + needle.size());
    if (colon == std::string::npos) return false;
    char* end = nullptr;
    const double val = std::strtod(body.c_str() + colon + 1, &end);
    if (end == body.c_str() + colon + 1 || !std::isfinite(val)) return false;
    out = val;
    return true;
}

}  // namespace

MjpegServer::MjpegServer(std::string host, int port, int jpeg_quality)
    : host_(std::move(host)), port_(port), quality_(jpeg_quality) {
    tj_dl_ = ::dlopen("libturbojpeg.so.0", RTLD_LAZY);
    if (!tj_dl_) tj_dl_ = ::dlopen("libturbojpeg.so", RTLD_LAZY);
    if (tj_dl_) {
        auto init_fn = reinterpret_cast<TjInitFn>(::dlsym(tj_dl_, "tjInitCompress"));
        tj_compress2_ = reinterpret_cast<TjCompress2Fn>(::dlsym(tj_dl_, "tjCompress2"));
        tj_free_ = reinterpret_cast<TjFreeFn>(::dlsym(tj_dl_, "tjFree"));
        tj_destroy_ = reinterpret_cast<TjDestroyFn>(::dlsym(tj_dl_, "tjDestroy"));
        if (init_fn && tj_compress2_ && tj_free_ && tj_destroy_) {
            tj_handle_ = init_fn();
        }
    }
    if (!tj_handle_) {
        std::fprintf(stderr, "[MJPEG] Warning: libturbojpeg not available; JPEG stream disabled\n");
    }
}

MjpegServer::~MjpegServer() {
    stop();
    if (tj_handle_ && tj_destroy_) {
        tj_destroy_(tj_handle_);
        tj_handle_ = nullptr;
    }
    if (tj_dl_) {
        ::dlclose(tj_dl_);
        tj_dl_ = nullptr;
    }
}

void MjpegServer::set_callbacks(RoiCallback on_roi, StopCallback on_stop) {
    on_roi_ = std::move(on_roi);
    on_stop_ = std::move(on_stop);
}

bool MjpegServer::start() {
    if (running_) return true;
    listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd_ < 0) return false;
    int yes = 1;
    ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port_));
    if (host_ == "0.0.0.0" || host_.empty()) {
        addr.sin_addr.s_addr = INADDR_ANY;
    } else {
        ::inet_pton(AF_INET, host_.c_str(), &addr.sin_addr);
    }

    if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0 ||
        ::listen(listen_fd_, 8) < 0) {
        ::close(listen_fd_);
        listen_fd_ = -1;
        return false;
    }

    running_ = true;
    encoder_thread_ = std::thread(&MjpegServer::encoder_loop, this);
    accept_thread_ = std::thread(&MjpegServer::accept_loop, this);
    std::fprintf(stderr, "[MJPEG] Listening on http://%s:%d/\n", host_.c_str(), port_);
    return true;
}

void MjpegServer::stop() {
    if (!running_.exchange(false)) return;
    if (listen_fd_ >= 0) {
        ::shutdown(listen_fd_, SHUT_RDWR);
        ::close(listen_fd_);
        listen_fd_ = -1;
    }
    in_cv_.notify_all();
    out_cv_.notify_all();
    if (accept_thread_.joinable()) accept_thread_.join();
    if (encoder_thread_.joinable()) encoder_thread_.join();
}

void MjpegServer::publish_bgr(const uint8_t* bgr, int width, int height, const PreviewStatus& status) {
    if (!running_) return;
    {
        std::lock_guard<std::mutex> lk(in_mu_);
        pending_bgr_.assign(bgr, bgr + static_cast<size_t>(width) * height * 3);
        pending_w_ = width;
        pending_h_ = height;
        pending_status_ = status;
        has_pending_ = true;
    }
    in_cv_.notify_one();
}

void MjpegServer::publish_status(const PreviewStatus& status) {
    if (!running_) return;
    const double now = monotonic_s();
    std::lock_guard<std::mutex> lk(out_mu_);
    ++frame_seq_;
    frame_times_.push_back(now);
    if (frame_times_.size() > 40) frame_times_.pop_front();
    latest_status_ = status;
    latest_status_.frames = frame_seq_;
}

bool MjpegServer::encode_bgr_to_jpeg(const uint8_t* bgr, int w, int h, std::vector<uint8_t>& out_jpeg) {
    if (!tj_handle_ || !tj_compress2_) return false;
    unsigned char* jpeg_buf = nullptr;
    unsigned long jpeg_size = 0;
    const int rc = tj_compress2_(tj_handle_, bgr, w, 0, h, kTjpfBgr, &jpeg_buf, &jpeg_size,
                                 kTjsamp420, quality_, kTjflagFastdct);
    if (rc != 0 || !jpeg_buf || jpeg_size == 0) {
        if (jpeg_buf) tj_free_(jpeg_buf);
        return false;
    }
    out_jpeg.assign(jpeg_buf, jpeg_buf + jpeg_size);
    tj_free_(jpeg_buf);
    return true;
}

void MjpegServer::encoder_loop() {
    std::vector<uint8_t> bgr;
    std::vector<uint8_t> jpeg;
    while (running_) {
        int w = 0, h = 0;
        PreviewStatus st;
        {
            std::unique_lock<std::mutex> lk(in_mu_);
            in_cv_.wait(lk, [&] { return !running_ || has_pending_; });
            if (!running_) break;
            bgr.swap(pending_bgr_);
            w = pending_w_;
            h = pending_h_;
            st = pending_status_;
            has_pending_ = false;
        }
        if (w <= 0 || h <= 0) continue;
        if (!encode_bgr_to_jpeg(bgr.data(), w, h, jpeg)) continue;

        const double now = monotonic_s();
        {
            std::lock_guard<std::mutex> lk(out_mu_);
            latest_jpeg_.swap(jpeg);
            ++frame_seq_;
            frame_times_.push_back(now);
            if (frame_times_.size() > 40) frame_times_.pop_front();
            latest_status_ = st;
            latest_status_.frames = frame_seq_;
        }
        out_cv_.notify_all();
    }
}

void MjpegServer::accept_loop() {
    while (running_) {
        sockaddr_in cli{};
        socklen_t len = sizeof(cli);
        int fd = ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&cli), &len);
        if (fd < 0) continue;
        int one = 1;
        ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        timeval tv{4, 0};
        ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
        std::thread(&MjpegServer::handle_client, this, fd).detach();
    }
}

std::string MjpegServer::build_status_json() {
    const double now = monotonic_s();
    PreviewStatus st;
    double fps = 0.0;
    {
        std::lock_guard<std::mutex> lk(out_mu_);
        st = latest_status_;
        if (frame_times_.size() > 1 && (now - frame_times_.back()) <= 1.5) {
            const double span = frame_times_.back() - frame_times_.front();
            if (span > 0.0) fps = static_cast<double>(frame_times_.size() - 1) / span;
        }
    }
    char buf[1280];
    char score_s[32] = "null", sep_s[32] = "null", ms_s[32] = "null", rknn_s[32] = "null", crop_s[32] = "null", tpl_s[16] = "null";
    char pn_s[384] = "null";
    if (st.has_score) std::snprintf(score_s, sizeof(score_s), "%.4f", st.score);
    if (st.has_peak_sep) std::snprintf(sep_s, sizeof(sep_s), "%.4f", st.peak_separation);
    if (st.has_timing) {
        std::snprintf(ms_s, sizeof(ms_s), "%.2f", st.track_ms);
        std::snprintf(rknn_s, sizeof(rknn_s), "%.2f", st.rknn_ms);
        std::snprintf(crop_s, sizeof(crop_s), "%.2f", st.crop_ms);
    }
    if (st.active_template_index >= 0) std::snprintf(tpl_s, sizeof(tpl_s), "%d", st.active_template_index);
    if (st.has_pn) {
        std::snprintf(
            pn_s, sizeof(pn_s),
            "{\"phase\":\"%s\",\"mavlink\":%s,\"clock_locked\":%s,"
            "\"a_lat\":%.3f,\"a_lon\":%.3f,\"a_z\":%.3f,\"t_go\":%.2f,"
            "\"roll_deg\":%.2f,\"pitch_deg\":%.2f,\"thrust\":%.3f}",
            st.pn_phase.c_str(), st.mavlink_connected ? "true" : "false",
            st.clock_locked ? "true" : "false",
            st.pn_a_lat, st.pn_a_lon, st.pn_a_z, st.pn_t_go,
            st.pn_roll_deg, st.pn_pitch_deg, st.pn_thrust);
    }
    std::snprintf(
        buf, sizeof(buf),
        "{\"frames\":%llu,\"fps\":%.2f,\"state\":\"%s\",\"tracking\":%s,"
        "\"score\":%s,\"peak_separation\":%s,\"track_ms\":%s,\"rknn_ms\":%s,"
        "\"crop_ms\":%s,\"active_template_index\":%s,\"recovery_scan\":%s,\"npu_freq_mhz\":%d,\"pn\":%s}",
        static_cast<unsigned long long>(st.frames), fps, st.state.c_str(),
        st.tracking ? "true" : "false", score_s, sep_s, ms_s, rknn_s, crop_s,
        tpl_s, st.recovery_scan ? "true" : "false", st.npu_freq_mhz, pn_s);
    return std::string(buf);
}

void MjpegServer::stream_mjpeg(int client_fd) {
    struct ClientCounterGuard {
        std::atomic<int>& counter;
        explicit ClientCounterGuard(std::atomic<int>& c) : counter(c) {
            counter.fetch_add(1, std::memory_order_relaxed);
        }
        ~ClientCounterGuard() {
            counter.fetch_sub(1, std::memory_order_relaxed);
        }
    } guard{active_mjpeg_clients_};

    const char* hdr =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: multipart/x-mixed-replace; boundary=lighttrack-frame\r\n"
        "Cache-Control: no-store\r\n\r\n";
    if (!send_all(client_fd, hdr, std::strlen(hdr))) return;

    uint64_t seen = 0;
    std::vector<uint8_t> packet;
    while (running_) {
        std::vector<uint8_t> jpeg;
        {
            std::unique_lock<std::mutex> lk(out_mu_);
            out_cv_.wait_for(lk, std::chrono::milliseconds(500), [&] { return !running_ || frame_seq_ != seen; });
            if (!running_) break;
            if (frame_seq_ == seen || latest_jpeg_.empty()) continue;
            seen = frame_seq_;
            jpeg = latest_jpeg_;
        }
        char part[192];
        const int plen = std::snprintf(
            part, sizeof(part),
            "--lighttrack-frame\r\nContent-Type: image/jpeg\r\nContent-Length: %zu\r\n\r\n",
            jpeg.size());
        packet.resize(static_cast<size_t>(plen) + jpeg.size() + 2);
        std::memcpy(packet.data(), part, static_cast<size_t>(plen));
        std::memcpy(packet.data() + plen, jpeg.data(), jpeg.size());
        packet[plen + jpeg.size()] = '\r';
        packet[plen + jpeg.size() + 1] = '\n';
        if (!send_all(client_fd, packet.data(), packet.size())) break;
    }
}

void MjpegServer::handle_client(int client_fd) {
    char req_buf[4096];
    const ssize_t n = ::recv(client_fd, req_buf, sizeof(req_buf) - 1, 0);
    if (n <= 0) {
        ::close(client_fd);
        return;
    }
    req_buf[n] = '\0';
    std::string req(req_buf, static_cast<size_t>(n));

    const size_t sp1 = req.find(' ');
    const size_t sp2 = (sp1 != std::string::npos) ? req.find(' ', sp1 + 1) : std::string::npos;
    if (sp1 == std::string::npos || sp2 == std::string::npos) {
        ::close(client_fd);
        return;
    }
    const std::string method = req.substr(0, sp1);
    std::string path = req.substr(sp1 + 1, sp2 - sp1 - 1);
    const size_t q = path.find('?');
    if (q != std::string::npos) path.resize(q);

    auto send_resp = [&](int code, const char* ctype, const std::string& body) {
        char h[256];
        const int hl = std::snprintf(
            h, sizeof(h),
            "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
            code, code == 200 ? "OK" : "Bad Request", ctype, body.size());
        send_all(client_fd, h, static_cast<size_t>(hl));
        send_all(client_fd, body.data(), body.size());
    };

    if (method == "GET" && path == "/") {
        send_resp(200, "text/html; charset=utf-8", kHtmlPage);
    } else if (method == "GET" && path == "/status") {
        send_resp(200, "application/json", build_status_json());
    } else if (method == "GET" && path == "/camera.mjpg") {
        stream_mjpeg(client_fd);
    } else if (method == "POST" && path == "/roi") {
        const size_t sep = req.find("\r\n\r\n");
        std::string body = (sep != std::string::npos) ? req.substr(sep + 4) : "";
        // If body arrived in a second TCP segment, read briefly.
        if (body.find("nh") == std::string::npos) {
            char extra[1024];
            const ssize_t m = ::recv(client_fd, extra, sizeof(extra) - 1, 0);
            if (m > 0) body.append(extra, static_cast<size_t>(m));
        }
        RoiRequest roi{};
        if (parse_json_double(body, "nx", roi.nx) && parse_json_double(body, "ny", roi.ny) &&
            parse_json_double(body, "nw", roi.nw) && parse_json_double(body, "nh", roi.nh)) {
            if (on_roi_) on_roi_(roi);
            send_resp(200, "application/json", "{\"ok\":true}");
        } else {
            send_resp(400, "application/json", "{\"ok\":false,\"error\":\"invalid roi\"}");
        }
    } else if (method == "POST" && path == "/stop") {
        if (on_stop_) on_stop_();
        send_resp(200, "application/json", "{\"ok\":true}");
    } else {
        const char* nf = "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
        send_all(client_fd, nf, std::strlen(nf));
    }
    ::close(client_fd);
}

}  // namespace lt

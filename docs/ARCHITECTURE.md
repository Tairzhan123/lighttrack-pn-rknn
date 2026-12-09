# Архитектура системы LightTrack INT8 + PN Guidance + EKF

Документ описывает архитектуру двух полностью синхронизированных реализаций бортового ПО:
1. **Khadas RK3588 (Linux)** — событийно-ориентированный стек на Python (`lighttrack_control/`) с нативным C++ V4L2/RGA-мостом и нулевым использованием OpenCV.
2. **RK3576 (Buildroot)** — монолитный C++17-стек (`cpp/`) с прямым RGA2-кропом из V4L2 NV12 и RKNN Zero-Copy DMA (`rknn_set_io_mem`).

---

## 1. Общая схема пайплайна Khadas RK3588 (`lighttrack_control/`)

```mermaid
flowchart LR
    CAM["V4L2 /dev/video33\n1920x1080 UYVY 30 FPS\n+ RGA -> 1280x720 BGR\n(camera-capture thread)"]
    FCU["ArduCopter FCU\n/dev/ttyACM0 921600\nATTITUDE 100 Hz\nTIMESYNC"]

    SYNC["ClockSync (MAX_RTT=50ms)\n+ AttitudeSynchronizer"]
    SM["StreamManager"]
    TRK["TrackingManager\n(lighttrack executor)\nRGA crop 0.6ms\n+ INT8 NPU 7.8ms\n+ BoxGuard"]
    EST["EventDrivenEstimator\nContinuousEKF (Q=0.05, R=0.0005)\nPixelScaleEKF (Vc in 3..16 m/s)"]
    GUID["CoordinatedNavigationHandler\nTrue PN Guidance Law\n(a_lat, a_lon, a_z)"]
    CTRL["DroneController\nDynamic FOV Pitch Guard (0 deg)\nAero Drag + Thrust SysID\nSET_ATTITUDE_TARGET"]
    FSM["StatesHandler\nINITIALIZATION -> FLIGHT\n<-> COORDINATE (hysteresis=5)"]

    OVL["EstimationOverlay\nCached BGR Sprites\n(Red Box + Blue EKF)"]
    GST["GstStreamer\n(async gst-streamer thread)\nRGA NV12 -> mpph265enc -> UDP"]
    MJPEG["MjpegPreviewServer\n(mjpeg-encoder thread)\nZero-copy raw BGR -> 10.5ms\n127.0.0.1:17833"]

    CAM --> SM
    SM -- "tracking=false" --> GST
    SM -- "tracking=true" --> TRK
    FCU <--> SYNC
    SYNC --> TRK
    SYNC --> EST
    TRK --> FSM
    TRK --> EST
    EST -- "1. publish FIRST (min latency)" --> GUID
    GUID --> CTRL
    FSM --> CTRL
    CTRL --> FCU
    EST -- "2. render AFTER control\n(always streams, zero FPS=0)" --> OVL
    OVL --> GST
    GST --> MJPEG
```

### Ключевые архитектурные гарантии RK3588
- **Разделение контура управления и визуализации:** `EventDrivenEstimator` сначала публикует `estimation_data` в `Guidance → Controller → MAVLink`, и только потом отрисовывает оверлей и отправляет кадр в стример.
- **Неблокирующий вывод видео:** `GstStreamer` работает в выделенном фоновом потоке `gst-streamer` с политикой latest-frame (`maxsize=1`), поэтому сетевой/кодековый джиттер никогда не тормозит трекер.
- **Zero-copy браузерное превью:** при `0` подключённых клиентах `MjpegPreviewServer` полностью пропускает JPEG-кодирование; при активном браузере использует `Image.frombuffer("RGB", (w, h), contig, "raw", "BGR", 0, 1)` (`10.5 ms` вместо `38.6 ms` без удержания GIL).
- **Отсутствие зависаний видео (`FPS: 0`):** любой ранний выход в `EventDrivenEstimator._process_vision_payload` (отклонённый кадр, `Recovery Scan`, `ekf_force_reset`, `High NIS`) всё равно вызывает `_render_and_stream`, сохраняя непрерывный поток 30 FPS.

---

## 2. Пайплайн C++17 для RK3576 (`cpp/`)

```mermaid
flowchart LR
    V4L["V4L2 / MPP Capture\n1280x720 NV12"]
    ROI["RgaOps::get_subwindow_nv12\nDirect NV12 -> 256x256 RGB\n(0.53 ms, zero full-frame BGR)"]
    NPU["LightTrackRknn\nrknn_set_io_mem Zero-Copy DMA\nINT8 RK3576 (Core0 / Core1)"]
    POL["Anti-Inflation & Policies\nclamp_box_aspect_and_step\ncompute_peak_separation (excl_r/c)\nLog-size BoxFilter + Spiral Recovery"]
    FC["FlightControlPipeline\nClockSync -> AttitudeSync\nTargetEstimator (EKF)\nPnGuidance -> FlightController\n(Dynamic FOV Pitch Guard)"]
    UART["MavlinkUart\nSET_ATTITUDE_TARGET\nTIMESYNC / HEARTBEAT"]
    HTTP["MjpegServer\nCrosshair + Corner Brackets\nBrowser ROI Control"]

    V4L --> ROI --> NPU --> POL --> FC --> UART
    V4L --> HTTP
    POL --> HTTP
    FC --> HTTP
```

---

## 3. Конечный автомат и отказоустойчивость (`StatesHandler`)

```mermaid
stateDiagram-v2
    [*] --> INITIALIZATION
    INITIALIZATION --> FLIGHT: camera + tracker + detector\n+ mavlink + controller ONLINE
    FLIGHT --> COORDINATE: stable_frame_threshold = 10\n& BoxGuard control_ready (0.2s)\n& TIMESYNC locked
    COORDINATE --> COORDINATE: partial / box_at_edge\n(measurement_valid & cls >= 0.70)\nOR unready_streak < 5
    COORDINATE --> FLIGHT: unready_streak >= 5\nOR High EKF NIS\nOR TIMESYNC lost\nOR Reset ROI
```

- **Гистерезис `max_unready_frames = 5`:** единичные смазы или краткие просадки уверенности не срывают заход на цель.
- **Толерантность к краю кадра (`partial / box_at_edge`):** когда цель касается границы кадра, оценка масштаба (`Vc`) замораживается на безопасном значении, но углы линии визирования (`λ_yaw`, `λ_pitch`) продолжают вести дрон в `COORDINATE`.
- **Восстановление после сбоя `TIMESYNC`:** при кратковременной смене эпохи часов `GuardedTracker.on_clock_epoch_changed()` сбрасывает только таймер валидации (`recovery_s = 0.2 s`), а не переводит трекер в необратимый `SELECT TARGET AGAIN`.

---

## 4. Бюджет задержек одного кадра (Khadas RK3588, 30 FPS = 33.3 ms)

| Этап | Поток | Измеренное время |
|---|---|---|
| Захват V4L2 1080p UYVY + RGA ресайз 720p BGR | `camera-capture` | ~3–4 ms (параллельно) |
| RGA кроп поискового окна `256×256` | `lighttrack` | `0.59 ms` p50 |
| RKNN INT8 инференс `x_model` (`NPU_CORE_0`) | `lighttrack` | `7.8 ms` |
| Постобработка + `peak_separation` + `BoxGuard` + `TrackedBox` | `lighttrack` | `~4.8 ms` |
| **Итого `Lighttrack.track()`** | `lighttrack` | **`13.2 ms` p50** |
| EKF (`delayed_update`) + PN Guidance + Controller + MAVLink | `asyncio` main | `~2 ms` |
| Отрисовка оверлея (кэшированные спрайты BGR) | `asyncio` main | `~1 ms` |
| H.265 MPP кодирование + UDP отправка | `gst-streamer` (async) | параллельно |
| Браузерный MJPEG 720p (`raw BGR` zero-copy) | `mjpeg-encoder` (async) | `10.5 ms` (параллельно; `0 ms` без браузера) |
| **Суммарный критический путь управления** | — | **`~16 ms` (< 33.3 ms → стабильные 30 FPS)** |

---

## 5. Карта соответствия модулей Python (RK3588) ↔ C++17 (RK3576)

| Подсистема | Python (`lighttrack_control/`) | C++17 (`cpp/`) |
|---|---|---|
| Калибровка и дисторсия камеры | `algorithms/camera.py` | `include/camera_model.hpp` |
| Синхронизация часов `TIMESYNC` | `algorithms/clock_sync.py` | `include/clock_sync.hpp` |
| Буфер и интерполяция IMU | `algorithms/synchronization.py` | `include/attitude_sync.hpp` |
| EKF линии визирования и масштаба | `algorithms/filters.py`, `application/estimation.py` | `include/ekf_filters.hpp`, `include/target_estimator.hpp` |
| Закон наведения True PN | `algorithms/guidance_law.py`, `application/guidance.py` | `include/pn_guidance.hpp` |
| Контроллер + Dynamic FOV Pitch Guard | `application/controller.py` | `include/flight_controller.hpp`, `src/flight_controller.cpp` |
| MAVLink интерфейс | `infrastructure/mavlink.py` | `include/mavlink_uart.hpp`, `src/mavlink_uart.cpp` |
| Трекер LightTrack RKNN | `infrastructure/inference/lighttrack.py` | `include/lighttrack_rknn.hpp`, `src/lighttrack_rknn.cpp` |
| Анти-инфляция и политики восстановления | `algorithms/tracking/recovery_policy.py`, `experimental/tracker_guard.py` | `include/recovery_policy.hpp`, `include/box_filter.hpp`, `include/template_memory.hpp` |
| Аппаратный кроп/ресайз RGA | `infrastructure/native/rga_bridge.cpp`, `infrastructure/rga.py` | `include/rga_ops.hpp`, `src/rga_ops.cpp` |
| Браузерное MJPEG-превью + ROI | `infrastructure/mjpeg_preview.py` | `include/mjpeg_server.hpp`, `src/mjpeg_server.cpp` |
| Профиль ЛА (SysID 13" рамы) | `configs/vehicle_quad_x_615_siyi_n7.json` | `include/flight_controller.hpp` (дефолты синхронизированы) |

# Архитектурный и технический паспорт проекта `lighttrack-pn-rknn` (Khadas RK3588 & RK3576)

## 1. Идейная суть и цель проекта
Бортовой комплекс визуального захвата, сопровождения и пропорционального наведения (**True Proportional Navigation**) для 13-дюймового мультироторного БПЛА с автопилотом **ArduCopter** (MAVLink `SET_ATTITUDE_TARGET`, `GUID_OPTIONS=8`) на одноплатных компьютерах **Rockchip RK3588 (Khadas)** и **RK3576 (Buildroot)**.

Система объединяет:
- аппаратный захват и препроцессинг видео (**V4L2 + Rockchip RGA**, ноль OpenCV в ядре);
- нейросетевой сиамский трекер **LightTrack INT8 RKNN** с 3-осевой компенсацией эгомоушена, защитой от инфляции бокса (`BoxGuard` + aspect-ratio leash), адаптивным `peak_separation` и спиральным восстановлением (`Spiral Recovery`);
- высокоточную синхронизацию часов **FCU ↔ Companion (`TIMESYNC`)** и непрерывный **Continuous EKF** с отложенной коррекцией (`delayed_update`) по 100 Гц данным IMU (`ATTITUDE`);
- закон наведения **True PN**, аэродинамическую компенсацию сопротивления и **Dynamic FOV Pitch Guard** для жёстко установленной камеры (`camera_pitch_deg = 0°`);
- неблокирующий видеопоток **RTP H.265 (MPP)** + локальный браузерный **MJPEG-предпросмотр с выделением ROI** (`127.0.0.1:17833`).

Репозиторий на GitHub: `https://github.com/Tairzhan123/lighttrack-pn-rknn` (ветка `main`).

---

## 2. Жёсткие архитектурные инварианты (НАРУШАТЬ ЗАПРЕЩЕНО)
1. **Ноль OpenCV (`cv2`) в боевом ядре:** в `lighttrack_control/` и `cpp/` запрещён импорт `cv2`. Используются только Rockchip RGA (`liblighttrack_rga.so` / `rga_ops.cpp`), NumPy, Pillow (только кэшированные спрайты и zero-copy `raw BGR` JPEG) и GStreamer.
2. **Неприкосновенность бортовой калибровки камеры:** файл `/home/khadas/PN/configs/camera.yaml` на плате Khadas откалиброван под конкретный объектив — при любых деплоях и обновлении `runtime.rk3588.json` поле `models.calibration` на плате обязано сохраняться как `"camera.yaml"`.
3. **Запрет зависания видеопотока (`FPS = 0`):** при активном трекинге (`is_tracking = True`) любой ранний выход в `EventDrivenEstimator._process_vision_payload` (`REJECTED`, `Recovery Scan`, `ekf_force_reset`, `Unaligned vision/IMU`, `High NIS`) обязан вызывать `_render_and_stream(...)`. Пилот и наземная станция должны видеть живые 30 FPS в любом состоянии автомата.
4. **Приоритет контура управления над визуализацией:** в `estimation.py` событие `estimation_data` публикуется в `Guidance → Controller → MAVLink` **ДО** отрисовки оверлеев и отправки кадра в стример.
5. **Паритет Python (RK3588) ↔ C++17 (RK3576):** все изменения математики PN, EKF, FOV Pitch Guard, `ClockSync`, анти-инфляции бокса и `peak_separation` синхронизируются в обеих реализациях и покрываются автотестами (**47 Python** + **9 C++17**).
6. **Безопасность на стенде:** в `configs/runtime.rk3588.json` выставлен боевой режим `"static_debug": false` (`THRUST MODE: REAL CONTROL`). Любые проверки захвата ROI на столе проводятся строго **без пропеллеров и в задизармленном состоянии**.
7. **Неизменяемость базового шаблона (`Init` anchor):** исходный шаблон цели в `TemplateMemory.anchor` никогда не перезаписывается; адаптивный EMA-шаблон обновляется только при стабильной форме (`Δaspect < 15%`, `cls >= 0.85`).

---

## 3. Структура рабочего пространства и реальные пути

### 3.1. Локальный репозиторий (macOS)
- **Корень проекта:** `/Users/tair/Downloads/selfie drone/rknn-camera-preview`
- **Боевой Python-стек (Khadas RK3588):** `lighttrack_control/`
  - `cli.py`, `config.py`, `bootstrap.py` — CLI (`--check`), валидация JSON-конфига, `AsyncExitStack` и порядок остановки.
  - `domain/` — `events.py`, `states.py`, `geometry.py`, `validation.py`.
  - `algorithms/` — `camera.py` (Браун–Конради + 2D Ньютон–Рафсон), `clock_sync.py`, `synchronization.py`, `filters.py` (`ContinuousEKF`, `PixelScaleEKF`), `guidance_law.py` (`ProportionalNavigationLaw`), `tracking/` (`box_filter.py`, `crop.py`, `recovery_policy.py`, `template_memory.py`, `tracked_box.py`).
  - `application/` — `tracking.py`, `estimation.py`, `guidance.py`, `controller.py`, `state_manager.py`, `stream_manager.py`, `detection.py`, `roi.py`, `zoom.py`.
  - `experimental/tracker_guard.py` — `BoxGuard` и `GuardedTracker`.
  - `infrastructure/` — `camera.py`, `rga.py`, `native/rga_bridge.cpp`, `image_ops.py`, `streaming.py`, `mjpeg_preview.py`, `mavlink.py`, `udp.py`, `flight_log.py`, `inference/` (`lighttrack.py`, `rknn_runtime.py`, `rknn_pool.py`, `yolo_detector.py`).
  - `visualization/overlays.py` — отрисовка боксов, контура EKF и кэшированных текстовых спрайтов прямо поверх BGR-массива.
- **Нативный C++17 стек (RK3576 Buildroot):** `cpp/`
  - `include/` — `lighttrack_rknn.hpp`, `recovery_policy.hpp`, `box_filter.hpp`, `template_memory.hpp`, `rga_ops.hpp`, `camera_model.hpp`, `clock_sync.hpp`, `attitude_sync.hpp`, `ekf_filters.hpp`, `target_estimator.hpp`, `pn_guidance.hpp`, `flight_controller.hpp`, `mavlink_uart.hpp`, `frame_source.hpp`, `mjpeg_server.hpp`.
  - `src/` — `lighttrack_rknn.cpp` (RKNN Zero-Copy `rknn_set_io_mem` + прямой кроп NV12), `rga_ops.cpp`, `flight_controller.cpp`, `mavlink_uart.cpp`, `frame_source.cpp`, `mjpeg_server.cpp`, `main.cpp`.
  - `build_rk3576.sh` — кросс-компиляция под `aarch64-linux-gnu.2.38` через `/opt/homebrew/bin/zig`.
  - `models/` — ONNX (`lighttrack_{init,update}.onnx`), INT8/FP16 для RK3576 и INT8 для RK3588 (`lighttrack_init_rk3588_int8.rknn` 2.4 МБ, `lighttrack_update_rk3588_256_int8.rknn` 3.5 МБ).
- **Конфигурации и профиль рамы:**
  - `configs/runtime.rk3588.json` — рабочий профиль Khadas RK3588.
  - `configs/runtime.rk3576.json` — рабочий профиль RK3576.
  - `configs/vehicle_quad_x_615_siyi_n7.json` — измеренные аэродинамические и динамические параметры 13" рамы.
- **Документация и готовые релизные пакеты:**
  - `README.md`, `docs/ARCHITECTURE.md`, `deploy/README.md`, `deploy/make_packages.sh`.
  - `dist/khadas-rk3588-pn-lighttrack.tar.gz` (`3.3 МБ`, автономный пакет с `install.sh`).
  - `dist/rk3576-cpp-pn-lighttrack.tar.gz` (`4.0 МБ`, автономный пакет с ARM64 бинарниками `bin/lighttrack_rk3576`, `bin/test_tracker_policies` и `run.sh`).
- **Инструменты анализа и симуляции:** `tools/build_rga.py`, `tools/sim_pid_pn.py`, `tools/analyze_thrust_sysid.py`, `tools/analyze_drag_runs.py`.
- **Тесты:** `tests/` (47 Python unit-тестов), `cpp/tests/test_tracker_policies.cpp` (9 нативных C++17 тестов).
- **Изолированная сторонняя папка (исключена в `.gitignore`):** `high_alt_drone_ws/` (273 МБ — отдельный проект ROS 2/Gazebo, не относится к `lighttrack-pn-rknn`).

### 3.2. Бортовой компьютер Khadas RK3588
- **Доступ:** `khadas@192.168.50.34` (SSH, пароль `khadas`).
- **Рабочий каталог:** `/home/khadas/PN`
- **Python virtualenv сервиса:** `/home/khadas/Desktop/stream_lighttrack_old/.venv/bin/python3`
- **Systemd-сервис:** `camera_starter.service` (запускает `python3 -m lighttrack_control --config /home/khadas/PN/configs/runtime.rk3588.json`, ждёт `/dev/ttyACM0`).
- **Камера:** `/dev/video33` (OS08A10 на CAM2 `4-0036`, 2 MIPI-линии, ядро `6.1.118 #3` `Image-os08a10-1080p60-autodefault` + ISP IQ `FpsValue=60, lsc_v2=0`), аппаратный выход `1920×1080 NV12 @ 60.02 FPS` → RGA ресайз в `1280×720 BGR` (`buffer_count: 2`). Стоковое ядро `/boot/Image` сохранено в меню `/boot/extlinux/extlinux.conf`.
- **Пакет ядра 1080p60:** `hardware/khadas-edge2-os08a10-24.04/` (патч `0001-os08a10-add-1080p60-modes-2-and-4-lane.patch`, ядро `Image-os08a10-1080p60-autodefault`, DTB, конфиг и `os08a10_default_default.json`).
- **Автопилот:** ArduCopter на `/dev/ttyACM0` (`921600 baud`, `ATTITUDE` 100 Гц, `TIMESYNC`).
- **Превью:** `http://127.0.0.1:17833/` через `ssh -L 17833:127.0.0.1:17833 khadas@192.168.50.34`.
- **Логи полётов:** `/home/khadas/PN/logs/flight-*.jsonl` (пишутся автоматически при арминге).

---

## 4. Физические параметры ЛА и настройки управления (SysID 13" рамы)
Подтверждены по реальным полётным логам ArduCopter (`00000024.BIN` + `new_pid_outdoors_logs`) и зафиксированы в `configs/vehicle_quad_x_615_siyi_n7.json`:
- **Рама / полётник:** Quad-X 615 (13"), SIYI N7, камера установлена жёстко горизонтально (`camera_pitch_deg = 0.0°`, `cam_fy ≈ 1005`, половина вертикального FOV `19.7°`).
- **Газ висения:** `hover_throttle = 0.305`.
- **Аэродинамика:** `drag_coeff = 0.0179`, `CdA_forward_m2 = 0.070`.
- **Продольное ускорение PN:** `base_acceleration = 2.5 м/с²`, `max_a_lon = 7.0 м/с²`.
- **EKF линии визирования:** `ContinuousEKF(process_noise=0.05, measurement_noise=0.0005)` (`σ ≈ 1.3°`, постоянная времени `τ ≈ 0.32 с`).
- **Оценка скорости сближения `Vc`:** EMA-сглаженная, диапазон `[3.0, 16.0] м/с` (`5.0 + norm_growth * 60.0`); при частичном боксе удерживается в `[4.0, 12.0] м/с`.
- **Dynamic FOV Pitch Guard (`controller.py` / `flight_controller.cpp`):** `fov_pitch_guard_enabled = true`, `fov_top_margin_px = 48.0`. Динамически ограничивает нос вниз (`pitch_fov_min_rad`), чтобы при разгоне дрон не «переныривал» цель за верхний край кадра.

---

## 5. История расследований и внедрённых исправлений

### 5.1. Разбор лётных логов по снегу (`00000024.BIN` + `flight-*.jsonl` + видео QGC)
- Подтверждено отсутствие роллинг-шаттера («желе») камеры вплоть до `16.2 м/с` (`pitch = -28.3°`, `VibeY 44–51 м/с²`).
- **Причины неудачных заходов в цель и фиксы:**
  1. Горизонтальная камера `0°` теряла цель за верхним краем кадра при сильном пикировании → добавлен **Dynamic FOV Pitch Guard** (`fov_top_margin_px = 48`).
  2. Старый `R = 0.1` в EKF давал синий бокс с лагом ~80 px выше красного → перенастроен на `Q = 0.05, R = 0.0005`.
  3. Широкий контрастный таргет `5:1` на снегу вызывал `1 461` ложных `peak_separation_rejected` → внедрена адаптивная анизотропная зона исключения (`excl_r, excl_c`) и пороги `min_peak_separation = 0.10`, `ambiguous_peak_separation = 0.20`.
  4. Мгновенный сброс `COORDINATE → FLIGHT` на 1 сбойном кадре или касании края → добавлен гистерезис `max_unready_frames = 5` и допуск `partial / box_at_edge` при `measurement_valid = True` и `cls >= 0.70`.

### 5.2. Ускорение пайплайна Khadas с `10.0 FPS` до `30.3 FPS` (INT8 + GIL + Zero-Copy)
1. **Квантование INT8 RK3588** (калибровка на реальных снежных кадрах `2026-12-09_09.10.10.mkv` в Docker `rknn-toolkit2:2.5.0-ready`):
   - `lighttrack_init_rk3588_int8.rknn` (`127×127 RGB u8`, `z_time: 6.21 ms → 3.35 ms`).
   - `lighttrack_update_rk3588_256_int8.rknn` (`256×256 RGB u8`, `x_time: 16.63 ms → 7.77 ms`, ускорение `2.15×`, точность совпадает с FP16 до `0.5 px`).
2. **Устранение 28-мс GIL-блокировки в `MjpegPreviewServer._encode_jpeg` (`mjpeg_preview.py`):**
   - `arr[..., ::-1]` + `Image.fromarray` занимало `38.6 ms` и держало GIL `~28 ms` на каждом кадре 720p — это резало трекинг до `14–17 FPS` и разгоняло `TIMESYNC RTT` до `39.4 ms`.
   - Заменено на zero-copy `Image.frombuffer("RGB", (w, h), np.ascontiguousarray(arr), "raw", "BGR", 0, 1)` → **`10.5 ms`** (`3.7×` быстрее, GIL освобождается в `libjpeg-turbo`); при `0` клиентах кодирование пропускается полностью.
3. **Асинхронный `GstStreamer` + пробуждение `CameraSource` по `asyncio.Event` + кэширование спрайтов `overlays.py`:**
   - Убран polling `sleep(0.005)` и лишнее копирование 720p-кадра в `StreamManager`.
4. **Стабилизация MAVLink и `TIMESYNC` (`mavlink.py`, `clock_sync.py`, `tracker_guard.py`, `tracking.py`):**
   - В `mavlink.py` убран 10 кГц busy-spin (`asyncio.sleep(0.0001)` → `0.001`).
   - В `clock_sync.py` (и `clock_sync.hpp`) `MAX_RTT` расширен `20 ms → 50 ms` (выбор минимального RTT `~3.6 ms` сохранён).
   - В `tracker_guard.py` добавлен `on_clock_epoch_changed()` — краткий сбой эпохи часов требует повторной валидации `0.2 s`, а не вечного `SELECT TARGET AGAIN`.

### 5.3. Устранение инфляции бокса, ложного `peak_separation_rejected` и фриза `FPS: 0`
1. **Фриз видео (`FPS: 0`) при `Recovery Scan`:** при аномалии `ekf_force_reset` выставлял `_estimation_started_at = time.monotonic() > frame.timestamp`, и `estimation.py` выходил без `_render_and_stream()`. Исправлено: все ранние выходы при `is_tracking = True` всегда стримят кадр.
2. **Инфляция / вытягивание бокса на соседний фон/рукав:**
   - В `lighttrack.py` и `lighttrack_rknn.cpp`: `lr: 0.40 → 0.18`, `penalty_k: 0.10 → 0.22`, покадровый clamp `[0.80×..1.25×]`, жёсткий коридор пропорций `[0.65×..1.55×]` от `init_aspect` (сохраняя свободный рост масштаба при сближении), запрет обновления EMA-шаблона при искажении пропорций `> 15%`.
   - В `tracker_guard.py`: демпфирование линейных скоростей размера `TrackedBox` (`vw, vh *= 0.2`).
   - В конфигах: `max_size_log_rate = 0.65`, `max_aspect_log_rate = 0.45`, `size_slack = 1.12`, `aspect_slack = 1.20`.
3. **Ложный `peak_separation_rejected` при `cls = 0.99`:** расширена зона исключения цели до `3..6` ячеек; для чёткого центрального захвата (`cls >= 0.95` при чистом фоне `bg_median < 0.20`) жёсткий отсев срабатывает только при `sep < 0.03` (закрытый объектив с `bg_median ~0.81` по-прежнему надёжно отсекается). Порог `recovery_min_anchor_similarity` снижен с `0.40` до `0.30`.
4. **Диагностика в браузерном HUD:** через `overlays.py` и `streaming.py` в `/status` проброшены живые `cls`, `sep`, `tpl`, `SPIRAL` и `NPU ms`.

---

## 6. Подтверждённые метрики (проверено на железе)
- **Idle на Khadas RK3588 (ядро OS08A10 1080p60, NV12, с открытым браузером 720p MJPEG):** `60.02 – 60.09 FPS` (было `23.5 FPS` на стоке).
- **Активный трекинг `COORDINATE` (INT8 + BoxGuard + EKF + PN + Controller + H.265 UDP):**
  - Без браузера (боевой полёт): **`58.2 – 59.62 Hz`** (`DroneControl PS: 59.62 Hz`, было `10.0 Hz`).
  - С открытым браузерным превью (`max_encode_fps = 20`, поток `lighttrack` закреплён на Cortex-A76 `cpu4–7`): **`48 – 50.1 Hz`**.
- **Задержки на Khadas RK3588:** RGA crop `0.59 ms` p50, NPU INT8 `x_model` `7.8–8.5 ms`, полный `Lighttrack.track()` `12.3–15.5 ms`, MJPEG `raw BGR` `10.5 ms` (ограничен до 20 FPS), `TIMESYNC RTT` `3.6–4.2 ms` (`0` обрывов), IMU `100.0 Hz`.
- **Прямой NV12 ROI-кроп C++17 (RK3576):** `0.53 ms` vs `2.22 ms` (полная конверсия в BGR), MAE `0.40`.
- **Автотесты:**
  - Python на Khadas (`/home/khadas/PN`): **47/47 OK** (`1.93 s`, `0 skipped`).
  - C++17 (`clang++ -std=c++17 -O2 -Wall -Wextra`): **9/9 PASS** (`0 warnings`).
  - Кросс-компиляция RK3576 (`zig c++ -target aarch64-linux-gnu.2.38`): **OK, 0 warnings** (`lighttrack_rk3576` `572 KB`, `test_tracker_policies` `506 KB`).

---

## 7. Основные рабочие команды

```bash
# 1. Локальные Python-тесты (macOS)
/Library/Developer/CommandLineTools/usr/bin/python3 -m unittest discover -s tests -p 'test_*.py'

# 2. Нативные C++17-тесты (macOS)
/Library/Developer/CommandLineTools/usr/bin/clang++ -std=c++17 -O2 -Wall -Wextra \
  -isysroot /Library/Developer/CommandLineTools/SDKs/MacOSX.sdk \
  -Icpp/include cpp/tests/test_tracker_policies.cpp cpp/src/rga_ops.cpp \
  cpp/src/flight_controller.cpp cpp/src/mavlink_uart.cpp \
  -o /tmp/test_tracker_policies && /tmp/test_tracker_policies

# 3. Кросс-компиляция RK3576 (ARM64) и пересборка автономных пакетов dist/
bash cpp/build_rk3576.sh
bash deploy/make_packages.sh

# 4. Установка пакета на Khadas RK3588 (сохраняет camera.yaml)
scp dist/khadas-rk3588-pn-lighttrack.tar.gz khadas@192.168.50.34:/tmp/
ssh khadas@192.168.50.34 "mkdir -p /tmp/pn_pkg && tar -xzf /tmp/khadas-rk3588-pn-lighttrack.tar.gz -C /tmp/pn_pkg && bash /tmp/pn_pkg/install.sh"

# 5. Открыть живое превью Khadas в браузере (http://127.0.0.1:17833/)
ssh -L 17833:127.0.0.1:17833 khadas@192.168.50.34
```

## 8. Особенности окружения и практические памятки
- **macOS sandbox:** использовать `/Library/Developer/CommandLineTools/usr/bin/python3`, `/Library/Developer/CommandLineTools/usr/bin/clang++` (с `-isysroot .../MacOSX.sdk`) и `/Library/Developer/CommandLineTools/usr/bin/git`.
- **Docker OrbStack (сборка RKNN INT8):** монтировать файлы через `/tmp/rknn_build:/work` с `--platform linux/amd64` (прямой mount `~/Downloads` может блокироваться правами macOS).
- **SSH к Khadas:** всегда передавать `-o StrictHostKeyChecking=no -o PreferredAuthentications=password -o PubkeyAuthentication=no`; многострочные скрипты передавать через `scp` в `/tmp/*.sh`, а не инлайнить в `expect`.
- **Часы Khadas:** при работе без NTP системная дата на Khadas может отставать от реальной (логи в `/home/khadas/PN/logs/flight-*.jsonl` именуются по часам платы — сверяйте по времени модификации и `time_boot_ms`).

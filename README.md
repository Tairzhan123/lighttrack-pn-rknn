# LightTrack INT8 + PN Guidance + EKF (Khadas RK3588 & RK3576)

Боевой программный комплекс визуального захвата, сопровождения и пропорционального наведения (True Proportional Navigation) для БПЛА с автопилотом ArduCopter (MAVLink `SET_ATTITUDE_TARGET`) на одноплатных компьютерах **Rockchip RK3588 (Khadas)** и **RK3576 (Buildroot)**.

Репозиторий содержит **две полностью синхронизированные реализации** с единой математикой наведения, фильтрации и защит трекера, а также **готовые к загрузке на платы пакеты** в папке [`dist/`](dist/).

---

## Что лежит в репозитории

| Папка / файл | Назначение |
|---|---|
| [`README.md`](README.md) | Этот файл — полное описание системы, PN, LightTrack и инструкции по запуску |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Подробная архитектура, схемы потоков данных (Mermaid), конечный автомат, бюджет задержек и карта соответствия Python ↔ C++17 |
| [`lighttrack_control/`](lighttrack_control/) | **Боевой стек для Khadas RK3588** (Python 3 + нативный V4L2/RGA C++ мост, **0 OpenCV**, INT8 RKNN, EKF, PN, Controller, MAVLink, H.265 UDP, MJPEG Preview) |
| [`cpp/`](cpp/) | **Нативный C++17 стек для RK3576** (прямой RGA2-кроп из NV12, RKNN Zero-Copy `rknn_set_io_mem`, INT8, EKF, PN, Controller, UART MAVLink, MJPEG-сервер + скрипт кросс-компиляции [`cpp/build_rk3576.sh`](cpp/build_rk3576.sh)) |
| [`cpp/models/`](cpp/models/) | Квантованные модели **INT8** и **FP16** для RK3588 и RK3576 + исходные ONNX |
| [`configs/`](configs/) | Конфиги [`runtime.rk3588.json`](configs/runtime.rk3588.json), [`runtime.rk3576.json`](configs/runtime.rk3576.json) и физический профиль рамы [`vehicle_quad_x_615_siyi_n7.json`](configs/vehicle_quad_x_615_siyi_n7.json) |
| [`hardware/khadas-edge2-os08a10-24.04/`](hardware/khadas-edge2-os08a10-24.04/) | Патч ядра `6.1.118`, собранный образ `Image-os08a10-1080p60-autodefault`, DTB и настройки ISP IQ для **OS08A10 `1920×1080 NV12 @ 60 FPS`** на Khadas Edge2 |
| [`deploy/`](deploy/) | Скрипт сборки релизных пакетов [`deploy/make_packages.sh`](deploy/make_packages.sh) и инструкции развёртывания [`deploy/README.md`](deploy/README.md) |
| [`dist/`](dist/) | **Готовые автономные пакеты для прямой загрузки на платы** (`khadas-rk3588-pn-lighttrack.tar.gz` и `rk3576-cpp-pn-lighttrack.tar.gz`) |
| [`tests/`](tests/) и [`cpp/tests/`](cpp/tests/) | Автономные тесты без железа (**47 Python-тестов** + **9 нативных C++17-тестов**) |
| [`tools/`](tools/) | Сборка RGA-моста (`build_rga.py`), 6-DoF симулятор PN/PID (`sim_pid_pn.py`), анализ тяги и сопротивления (`analyze_thrust_sysid.py`, `analyze_drag_runs.py`) |

---

## Проверенные показатели (Khadas RK3588, реальное железо)

| Параметр | Результат |
|---|---|
| Частота в ожидании (`FLIGHT`, OS08A10 1080p60 NV12 → 720p BGR через RGA) | **`60.02 – 60.09 FPS`** (100% аппаратной частоты камеры) |
| Полный боевой цикл (`COORDINATE`: RGA + LightTrack INT8 + BoxGuard + EKF + PN + Controller + H.265 UDP) | **`58.2 – 59.62 Hz`** в полёте / **`48 – 50.1 Hz`** с открытым браузером (`max_encode_fps = 20`, Cortex-A76 `cpu4–7`) |
| Инференс `lighttrack_update_rk3588_256_int8.rknn` на NPU | **`7.8 ms`** (полный `Lighttrack.track()` — **`13.2 ms` p50**) |
| Кодирование браузерного MJPEG 1280×720 (`raw BGR` zero-copy) | **`10.5 ms`** (при 0 клиентах — `0 ms`, пропускается) |
| Синхронизация часов с FCU (`TIMESYNC`, 100 Hz `ATTITUDE`) | **`0` обрывов**, `RTT ≈ 3.6 ms`, погрешность `< 3 ms` |
| Автотесты | **47/47 Python OK** (на Khadas) + **9/9 C++17 OK** |

---

## Как устроен LightTrack (визуальный трекер)

Файлы:
- Python (RK3588): [`lighttrack_control/infrastructure/inference/lighttrack.py`](lighttrack_control/infrastructure/inference/lighttrack.py), [`lighttrack_control/experimental/tracker_guard.py`](lighttrack_control/experimental/tracker_guard.py), [`lighttrack_control/algorithms/tracking/`](lighttrack_control/algorithms/tracking/)
- C++17 (RK3576): [`cpp/src/lighttrack_rknn.cpp`](cpp/src/lighttrack_rknn.cpp), [`cpp/include/recovery_policy.hpp`](cpp/include/recovery_policy.hpp), [`cpp/include/box_filter.hpp`](cpp/include/box_filter.hpp), [`cpp/include/template_memory.hpp`](cpp/include/template_memory.hpp)

Ключевые механизмы:
1. **INT8 RKNN-модели**:
   - Шаблон (`init`): `127×127 RGB uint8` (`2.4 MB` на RK3588 / `3.6 MB` на RK3576) — запускается на `NPU_CORE_1`.
   - Поиск (`update`): `256×256 RGB uint8` (`3.5 MB` на RK3588 / `4.8 MB` на RK3576) — запускается на `NPU_CORE_0`.
   - Автоопределение формата выхода `cls` (логиты vs готовые вероятности `[0, 1]`) исключает двойной `sigmoid`.
2. **Эгомоушен-компенсация по 3 осям**:
   - На каждом кадре по интерполированным углам FCU (`roll`, `pitch`, `yaw`) в момент съёмки кадра (`driver_timestamp`) сдвигается окно поиска и история фильтра через калиброванную модель камеры (`camera.yaml`, Браун–Конради без OpenCV).
3. **Защита от инфляции и вытягивания bounding box**:
   - Плавный коэффициент масштаба `lr = 0.18` и штраф искажения формы `penalty_k = 0.22`.
   - Покадровый clamp предсказания `[0.80×..1.25×]` и жёсткий коридор пропорций `w/h ∈ [0.65×..1.55×]` от исходного ROI: при подлёте к цели масштаб растёт свободно, но рамка не может вытянуться на соседний фон/руку.
   - Демпфирование линейных скоростей размера (`vw, vh *= 0.2`) и строгие лимиты в `BoxGuard` (`max_size_log_rate = 0.65`, `max_aspect_log_rate = 0.45`, `size_slack = 1.12`, `aspect_slack = 1.20`).
   - Адаптивный EMA-шаблон обновляется только при стабильном захвате (`cls >= 0.85`, отклонение пропорций `< 15%`), не изменяя исходный неизменяемый `Init` anchor.
4. **Адаптивный `peak_separation` + спиральный поиск (`Spiral Recovery`)**:
   - Исключает собственный след цели в карте `16×16` (`excl_r, excl_c ∈ [3..6]`).
   - При чётком центральном захвате (`cls >= 0.95` на чистом фоне `median < 0.20`) не даёт ложного сброса от одиночной помехи рядом, но продолжает надёжно отбрасывать закрытый объектив (`median ~0.81`).
   - При потере цели выполняет локальный и многомасштабный спиральный поиск с проверкой косинусного сходства центральной области `4×4` к исходному шаблону (`recovery_min_anchor_similarity = 0.30`).
5. **Анти-фриз видеопотока**:
   - Даже при `Recovery Scan`, `ekf_force_reset`, `High NIS` или `REJECTED` видеопоток (H.265 UDP и браузерный MJPEG) **никогда не останавливается** и продолжает идти на полных 30 FPS.

---

## Как устроен PN (оценка состояния, наведение и управление)

Файлы:
- Python (RK3588):
  - Синхронизация часов и IMU: [`clock_sync.py`](lighttrack_control/algorithms/clock_sync.py), [`synchronization.py`](lighttrack_control/algorithms/synchronization.py), [`mavlink.py`](lighttrack_control/infrastructure/mavlink.py)
  - EKF-оценка: [`filters.py`](lighttrack_control/algorithms/filters.py), [`estimation.py`](lighttrack_control/application/estimation.py)
  - Закон наведения PN: [`guidance_law.py`](lighttrack_control/algorithms/guidance_law.py), [`guidance.py`](lighttrack_control/application/guidance.py)
  - Контроллер углов и тяги: [`controller.py`](lighttrack_control/application/controller.py), [`state_manager.py`](lighttrack_control/application/state_manager.py)
- C++17 (RK3576):
  - [`clock_sync.hpp`](cpp/include/clock_sync.hpp), [`attitude_sync.hpp`](cpp/include/attitude_sync.hpp), [`ekf_filters.hpp`](cpp/include/ekf_filters.hpp), [`target_estimator.hpp`](cpp/include/target_estimator.hpp), [`pn_guidance.hpp`](cpp/include/pn_guidance.hpp), [`flight_controller.hpp`](cpp/include/flight_controller.hpp), [`flight_controller.cpp`](cpp/src/flight_controller.cpp)

Цепочка наведения:
1. **Синхронизация времени (`TIMESYNC`)**:
   - Минимально-RTT фильтр (`MAX_RTT = 50 ms`, `MAX_AGE = 5 s`) переводит `time_boot_ms` автопилота в монотонное время бортового компьютера с точностью `< 3 ms`.
   - При кратковременном переключении эпохи `TIMESYNC` трекер не блокируется навсегда, а переподтверждает `control_ready` через `recovery_s = 0.2 s`.
2. **Continuous EKF с отложенной коррекцией (`delayed_update`)**:
   - По 100 Гц данным IMU (`ATTITUDE`) углы линии визирования `λ_yaw`, `λ_pitch` и их угловые скорости `λ̇_yaw`, `λ̇_pitch` интегрируются непрерывно, а при приходе кадра камеры откатываются ровно к `driver_timestamp` и корректируются (`Q = 0.05`, `R = 0.0005` — быстрый отклик без лага).
   - Оценка скорости сближения `Vc` сглажена EMA и ограничена физическим диапазоном `[3, 16] м/с` (`PixelScaleEKF`).
3. **True Proportional Navigation (`ProportionalNavigationLaw`)**:
   - Формирует боковое (`a_lat = N · Vc · λ̇_yaw`), вертикальное (`a_z = N · Vc · λ̇_pitch`) и продольное (`a_lon`) командные ускорения с учётом аэродинамического сопротивления (`drag_coeff = 0.0179`, `CdA_forward_m2 = 0.070`), измеренной эффективности тяги (`hover_throttle = 0.305`) и сглаживанием скорости изменения углов.
4. **Dynamic FOV Pitch Guard (для камеры `camera_pitch_deg = 0°`)**:
   - В [`controller.py`](lighttrack_control/application/controller.py) и [`flight_controller.cpp`](cpp/src/flight_controller.cpp) динамически ограничивает пикирующий тангаж так, чтобы цель всегда оставалась ниже верхнего края кадра с запасом `fov_top_margin_px = 48 px` (не даёт дрону «наклонить нос» и потерять цель за верхним краем при камере, установленной под 0°).
5. **Конечный автомат и выдача команд**:
   - В режиме `COORDINATE` подтверждает `GUID_OPTIONS = 8` (чистая тяга) и отправляет `SET_ATTITUDE_TARGET` в ArduCopter.
   - Допускает кратковременные сбои (`max_unready_frames = 5`) и частичный выход рамки к краю кадра (`partial / box_at_edge` при `cls >= 0.70`) без мгновенного срыва атаки.

---

## Готовые пакеты для загрузки на платы (`dist/`)

В папке [`dist/`](dist/) лежат два полностью самодостаточных архива, собранные скриптом [`deploy/make_packages.sh`](deploy/make_packages.sh):

### 1. Пакет для Khadas RK3588: `dist/khadas-rk3588-pn-lighttrack.tar.gz` (~5.8 МБ)
Внутри: полный `lighttrack_control/`, `configs/` (`runtime.rk3588.json`, `vehicle_quad_x_615_siyi_n7.json`, `camera.example.yaml`), INT8 модели RK3588 (`lighttrack_init_rk3588_int8.rknn` + `lighttrack_update_rk3588_256_int8.rknn`), `tools/build_rga.py`, все 47 тестов, документация и скрипт `install.sh`.

Установка на Khadas:
```bash
scp dist/khadas-rk3588-pn-lighttrack.tar.gz khadas@192.168.50.34:/tmp/
ssh khadas@192.168.50.34 "mkdir -p /tmp/pn_pkg && tar -xzf /tmp/khadas-rk3588-pn-lighttrack.tar.gz -C /tmp/pn_pkg && bash /tmp/pn_pkg/install.sh"
```
Скрипт `install.sh`:
- копирует всё в `/home/khadas/PN`, **сохраняя** ваш откалиброванный `/home/khadas/PN/configs/camera.yaml`;
- собирает `build/liblighttrack_rga.so` (если ещё не собран);
- прогоняет все **47/47 unit-тестов** прямо на плате;
- перезапускает `camera_starter.service` (если установлен).

Браузерное превью (30 FPS, выделение ROI мышкой):
```bash
ssh -L 17833:127.0.0.1:17833 khadas@192.168.50.34
# Открыть в браузере: http://127.0.0.1:17833/
```

### 2. Пакет для RK3576 (Buildroot C++17): `dist/rk3576-cpp-pn-lighttrack.tar.gz` (~8.5 МБ)
Внутри: скомпилированный ARM64-бинарник `bin/lighttrack_rk3576` + тестовый бинарник `bin/test_tracker_policies`, INT8 модели RK3576 (`lighttrack_init_rk3576_int8.rknn`, `lighttrack_update_rk3576_256_int8.rknn`), конфиги, документация и `run.sh`.

Установка и запуск на RK3576:
```bash
scp dist/rk3576-cpp-pn-lighttrack.tar.gz root@<rk3576-ip>:/tmp/
ssh root@<rk3576-ip> "mkdir -p /opt/lighttrack_pn && tar -xzf /tmp/rk3576-cpp-pn-lighttrack.tar.gz -C /opt/lighttrack_pn"
# Проверить встроенные C++ тесты прямо на плате:
ssh root@<rk3576-ip> "/opt/lighttrack_pn/bin/test_tracker_policies"
# Запустить трекер + PN:
ssh root@<rk3576-ip> "/opt/lighttrack_pn/run.sh"
```

Пересборка пакетов и бинарника RK3576 на Mac:
```bash
bash cpp/build_rk3576.sh          # Кросс-компиляция C++17 для RK3576 через Zig
bash deploy/make_packages.sh      # Пересборка обоих архивов в dist/
```

---

## Запуск автотестов

```bash
# Python (47 тестов)
python3 -m unittest discover -s tests -p 'test_*.py' -v

# C++17 нативно на macOS/Linux (9 тестов)
clang++ -std=c++17 -O2 -Wall -Wextra -Icpp/include \
  cpp/tests/test_tracker_policies.cpp cpp/src/rga_ops.cpp \
  cpp/src/flight_controller.cpp cpp/src/mavlink_uart.cpp \
  -o /tmp/test_tracker_policies && /tmp/test_tracker_policies
```

---

## Безопасность

- В `configs/runtime.rk3588.json` включён боевой режим `"static_debug": false` (`THRUST MODE: REAL CONTROL`).
- При любых стендовых проверках захвата ROI на столе **снимайте пропеллеры и держите дрон задизармленным**.
- При первом облётe после обновления параметров убедитесь, что `logging.enabled = true`, и проверьте запись `.jsonl` в `/home/khadas/PN/logs/` после арминга.

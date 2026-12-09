# LightTrack Control & RKNN Camera Preview (RK3588 / Khadas)

Единый самодостаточный боевой пакет `lighttrack_control` для визуального сопровождения, оценки состояния (EKF + IMU), наведения (PN → MAVLink `SET_ATTITUDE_TARGET`) и надёжного видеопотока на плате RK3588, объединённый с инженерными преимуществами `rknn-camera-preview`.

## Ключевые архитектурные улучшения

- **Ноль OpenCV (`cv2`) в ядре**:
  - Захват и препроцессинг: аппаратный **V4L2 + Rockchip RGA** (`lighttrack_control/infrastructure/native/rga_bridge.cpp`) или **GStreamer + NumPy/Pillow** (`camera.py`, `image_ops.py`).
  - Калибровка и дисторсия камеры (`algorithms/camera.py`): точная модель Брауна–Конради + 2D Ньютон–Рафсон на чистом NumPy.
  - Отрисовка оверлеев (`visualization/overlays.py`): чистый Pillow без дублирования `render()` / `render_ekf()`.
- **Надёжный GStreamer-слой (`infrastructure/streaming.py`, `infrastructure/camera.py`)**:
  - Все внешние параметры (`host`, `port`, `device`, `uri`, `location`) передаются через `set_property`, без подстановки в строку `Gst.parse_launch`.
  - Явная проверка `set_state(PLAYING)`, `push-buffer`, `Gst.Bus` ошибок, выравнивание строк RGB/BGR до 4 байт, монотонные относительные PTS.
  - Опциональная локальная запись **MP4** (`mpph264enc` / `mpph265enc` + `faststart=true`, корректная финализация EOS и очистка пустого файла при аварии).
  - Опциональный локальный **браузерный MJPEG-предпросмотр** (`infrastructure/mjpeg_preview.py`, `127.0.0.1:17833` для SSH-туннеля): неблокирующее кодирование, один `write()` на кадр, честный расчёт FPS с обнулением при простое, быстрое и безопасное завершение.
- **Безопасный RKNN-инференс (`infrastructure/inference/`)**:
  - Единая обёртка `RknnModel` (`rknn_runtime.py`) и переписанный `rknnPoolExecutor` (`rknn_pool.py`): **без `exit()`**, с автоматическим освобождением ресурсов при частичном сбое, потокобезопасными блокировками и обязательной проверкой `np.isfinite` / формы тензоров.
  - Чистый `Lighttrack` (`infrastructure/inference/lighttrack.py`) со встроенным `algorithms/tracking/crop.py` (без внешних `py_binder` и `lib`), исправлением транспонирования в `update_z_state`, численно стабильным `sigmoid` и защитой от деления на ноль.
  - Чистый `yolo_detector.py` (замена `func2.py`) без глобального изменяемого состояния.

## Структура

```text
lighttrack_control/
  cli.py                        CLI и сухой прогон --check без железа
  config.py                     Типизированный JSON-конфиг (вкл. recording и preview)
  bootstrap.py                  Composition root, AsyncExitStack, порядок shutdown
  domain/                       События, состояния, валидация, геометрия
  algorithms/                   EKF, калибровка (чистый NumPy), синхронизация, crop/tracking
  application/                  TrackingManager, NnDetectorManager, Estimator, Guidance, Controller, PTZ
  infrastructure/
    camera.py                   V4L2+RGA или GStreamer (v4l2src / файл) без OpenCV
    streaming.py                RTP H.265 + опциональная запись MP4 + MJPEG preview
    mjpeg_preview.py            Локальный HTTP MJPEG-сервер (127.0.0.1)
    image_ops.py                RGA + NumPy/Pillow fallback (resize, BGR↔RGB, NV12)
    rga.py / native/rga_bridge.cpp  Нативный C++ мост V4L2 DMA-BUF + Rockchip RGA
    inference/                  RknnModel, rknnPoolExecutor, Lighttrack, yolo_detector
    mavlink.py / udp.py / flight_log.py / ptz/
  visualization/overlays.py     Оверлеи на Pillow
configs/
  runtime.example.json          Пример полной конфигурации
  runtime.rk3588.json           Профиль RK3588 (3 ядра NPU, UYVY, 1080p→720p)
  runtime.rk3576.json           Профиль RK3576 (2 ядра NPU, RGA2, NV12 / v4l2loopback)
  camera.example.yaml           Пример калибровки PINHOLE
tools/build_rga.py              Сборка liblighttrack_rga.so на плате RK3588
tests/                          Автономные тесты без оборудования (включая запрет cv2)
```

## Установка, сборка и запуск на Khadas (RK3588)

```sh
# 1. Установка зависимостей (Python >= 3.9)
pip install -e .

# 2. Сборка RGA-моста на плате (если используется image_processing.backend = "rga")
python3 tools/build_rga.py

# 3. Создание и проверка конфигурации без открытия железа
cp configs/runtime.example.json configs/runtime.json
python3 -m lighttrack_control --config configs/runtime.json --check

# 4. Запуск боевого приложения
python3 -m lighttrack_control --config configs/runtime.json
```

Для просмотра браузерного предпросмотра (при `"preview": {"enabled": true}` в `runtime.json`) пробросьте порт по SSH и откройте `http://127.0.0.1:17833/`:

```sh
ssh -L 17833:127.0.0.1:17833 khadas@<board-ip>
```

Для локальной записи MP4 одновременно с RTP-потоком включите секцию `"recording"` в `runtime.json`.

## Автотесты (без камеры, FCU и RKNN)

```sh
python3 -m unittest discover -s tests -v
```

---

## Автономные стендовые утилиты предпросмотра (legacy)

В корне репозитория сохранены исходные автономные утилиты без автопилота:
- `preview.py` + `video.py` + `bench.py` — локальный тест SIFT + MobileNet v1 на эталонной фотографии (`reference.jpg`).
- `browser_preview.py` + `tag_overlay.py` + `tag_reader.c` — отдельный прототип с карточкой AprilTag (`tag-card.png`).

# Готовые пакеты для загрузки на платы (`dist/`)

В папке [`../dist/`](../dist/) лежат два автономных архива, собранных из актуального кода и моделей INT8:

| Архив | Платформа | Содержимое |
|---|---|---|
| `dist/khadas-rk3588-pn-lighttrack.tar.gz` | **Khadas RK3588** (Linux) | `lighttrack_control/`, `configs/runtime.rk3588.json`, `vehicle_quad_x_615_siyi_n7.json`, INT8 модели RK3588, `tools/build_rga.py`, 47 тестов, `docs/ARCHITECTURE.md`, `install.sh` |
| `dist/rk3576-cpp-pn-lighttrack.tar.gz` | **RK3576** (Buildroot) | ARM64 бинарники `bin/lighttrack_rk3576` и `bin/test_tracker_policies`, INT8 модели RK3576, конфиги, `docs/ARCHITECTURE.md`, `run.sh` |

## Загрузка на Khadas RK3588

```bash
scp dist/khadas-rk3588-pn-lighttrack.tar.gz khadas@192.168.50.34:/tmp/
ssh khadas@192.168.50.34 "mkdir -p /tmp/pn_pkg && tar -xzf /tmp/khadas-rk3588-pn-lighttrack.tar.gz -C /tmp/pn_pkg && bash /tmp/pn_pkg/install.sh"
```

> `install.sh` автоматически сохраняет существующую калибровку `/home/khadas/PN/configs/camera.yaml`, при необходимости собирает `liblighttrack_rga.so`, прогоняет все 47 тестов и перезапускает `camera_starter.service`.

## Загрузка на RK3576 (Buildroot)

```bash
scp dist/rk3576-cpp-pn-lighttrack.tar.gz root@<rk3576-ip>:/tmp/
ssh root@<rk3576-ip> "mkdir -p /opt/lighttrack_pn && tar -xzf /tmp/rk3576-cpp-pn-lighttrack.tar.gz -C /opt/lighttrack_pn"
ssh root@<rk3576-ip> "/opt/lighttrack_pn/bin/test_tracker_policies"
ssh root@<rk3576-ip> "/opt/lighttrack_pn/run.sh"
```

## Пересборка архивов после правок кода

```bash
bash cpp/build_rk3576.sh
bash deploy/make_packages.sh
```

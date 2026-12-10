# Единая архитектура автономного роя БПЛА (HFSM)

**Подсистемы:** `Swarm (CBBA)` + `GNSS / No-GNSS Navigation (WildNav + OptFlow + IMU)` + `Obstacle Avoidance (4× dToF APF + Front-Cam TTC + OMPL)` + `Terminal Engagement (YOLOv7-tiny RKNN + LightTrack INT8 + True 3D PN)`  
**Целевой автопилот:** `ArduCopter` (MAVLink `921600`, EKF3 `EK3_SRC1/SRC2/SRC3`)  
**Целевые вычислители:** `RK3588` (3 ядра NPU) и `RK3576` (2 ядра NPU)

---

## 1. Архитектурный принцип: 3 ортогональных автомата + Единый Арбитр

Чтобы избежать комбинаторного взрыва плоской FSM (`Фаза × Навигация × Уклонение × Связь`), система разделена на **три ортогональных автомата** и **одного владельца канала MAVLink (`FlightCommandArbiter`)**:

1. **`MissionHFSM`** — жизненный цикл задачи (аукцион роя, взлёт, эшелонированный перелёт, поиск в секторе, подтверждение цели от `YOLOv7-tiny RKNN`, терминальное наведение `LightTrack + True PN`, повторный заход, возврат/посадка).
2. **`NavigationSupervisorFSM`** — прозрачное для планировщиков переключение источников навигации ArduCopter EKF3: `EK3_SRC1 (GNSS)` ↔ `EK3_SRC2 (OpticalFlow + WildNav ExtNav)` ↔ `EK3_SRC3 (OpticalFlow + IMU DR)` → `ATTITUDE_ONLY` с защитой от подавления и спуфинга.
3. **`ObstacleAvoidancePolicySupervisor`** — управление режимом уклонения (`FULL`, `SOFT_CORRIDOR`, `INHIBIT_FRONT`), чтобы во время терминальной атаки `LightTrack + PN` передний dToF и фронтальный оптический поток не тормозили дрон о саму цель.
4. **`SwarmMissionBridge` (CBBA)** — децентрализованное распределение секторов поиска (`AREA_SECTOR`) и обнаруженных целей (`POINT_TARGET`), протокол захвата `TARGET_CLAIMED` и автономный режим `COMMS_ISOLATED` при глушении mesh-сети.
5. **`FlightCommandArbiter`** — единственный писатель MAVLink (`SET_POSITION_TARGET_LOCAL_NED` vs `SET_ATTITUDE_TARGET`) с безударным перехватом (`bumpless handoff`) и watchdog `200 мс` → `SAFE_HOLD`.

```mermaid
flowchart TD
    subgraph SWARM["Роевой слой (UDP / CycloneDDS Mesh)"]
        CBBA["CBBA Swarm Bridge\ncbba_swarm_control\nAREA_SECTOR + POINT_TARGET"]
    end

    subgraph CORE["Unified Autonomy Runtime (unified_autonomy/)"]
        HFSM["Mission HFSM"]
        NAVFSM["Navigation Supervisor FSM\nAnti-Jam + Anti-Spoof + Mahalanobis Gate"]
        OAPOL["OA Policy Supervisor\nFULL / SOFT_CORRIDOR / INHIBIT_FRONT"]
        ACQ["Target Acquisition Pipeline\nYOLOv7-tiny RKNN -> K/N Confirm -> ROI"]
        ARB["FlightCommandArbiter\nSingle-Writer MAVLink + 200ms Watchdog"]
    end

    subgraph NAV["Навигация (wildnavonnx + ArduPilot EKF3)"]
        WILD["WildNav Worker\nSuperPoint + LightGlue RKNN 0.5-2Hz"]
        EKF["ArduCopter EKF3\nIMU 1kHz + OptFlow 50Hz + Baro/Rng"]
        WILD -->|"VISION_POSITION_ESTIMATE"| EKF
        NAVFSM -->|"MAV_CMD_SET_EKF_SOURCE_SET"| EKF
    end

    subgraph AVOID["Уклонение (high_alt_drone_ws)"]
        OMPL["Global Planner OMPL\nOctoMap + Temp Obstacles"]
        APF["Local Planner APF\n4x dToF + Front-Cam TTC + Neighbors"]
        SNAP["Minimum Snap Adapter\nPVA / VEL / HOLD"]
        OMPL --> SNAP
        APF --> SNAP
        APF -->|"/replan_request"| OMPL
    end

    subgraph TERM["Терминальное наведение 30 FPS (lighttrack_control / cpp)"]
        YOLO["YOLOv7-tiny RKNN\n5-10 FPS (SEARCH)"]
        LT["LightTrack INT8 RKNN\n30 FPS (TERMINAL)"]
        PN["ContinuousEKF + PixelScaleEKF\n+ True 3D PN + FOV Guard"]
        YOLO --> ACQ
        ACQ -->|"Confirmed ROI"| LT
        LT --> PN
    end

    FCU["ArduCopter FCU\nUART 921600 + TIMESYNC"]

    CBBA <--> HFSM
    EKF --> NAVFSM
    EKF --> HFSM
    EKF --> OMPL
    EKF --> APF
    EKF --> WILD
    HFSM --> OAPOL
    OAPOL --> APF
    HFSM --> OMPL
    HFSM --> LT
    HFSM --> ARB
    SNAP -->|"SET_POSITION_TARGET_LOCAL_NED"| ARB
    PN -->|"SET_ATTITUDE_TARGET"| ARB
    ARB --> FCU
    FCU --> EKF
    FCU -->|"ATTITUDE 100Hz"| PN
```

---

## 2. Графы состояний (HFSM)

### 2.1 Mission HFSM

```mermaid
stateDiagram-v2
    [*] --> INIT
    INIT --> PREFLIGHT_SYNC: "Sensors + EKF + RKNN Ready"
    PREFLIGHT_SYNC --> SWARM_AUCTION: "Mission Area Loaded"
    SWARM_AUCTION --> TAKEOFF: "CBBA Converged / Isolated Fallback"
    TAKEOFF --> TRANSIT_TO_AREA: "Reached Transit Altitude Layer"
    TRANSIT_TO_AREA --> AREA_SEARCH: "Entered Assigned Sector"
    AREA_SEARCH --> TARGET_VERIFY: "YOLO-RKNN Candidate"
    TARGET_VERIFY --> AREA_SEARCH: "Rejected / Already Claimed"
    TARGET_VERIFY --> TERMINAL_TRACK_PN: "K/N Confirmed + Claim Won"
    AREA_SEARCH --> TRANSIT_TO_AREA: "Sector Cleared -> Next Task"
    AREA_SEARCH --> RTB_LAND: "All Tasks Done / Low Battery"
    TERMINAL_TRACK_PN --> IMPACT_DONE: "Terminal Commit / Impact"
    TERMINAL_TRACK_PN --> REATTACK_CLIMB: "Target Lost > 2.5s / Unsafe Floor"
    REATTACK_CLIMB --> AREA_SEARCH: "Safe Altitude Reached"
    REATTACK_CLIMB --> RTB_LAND: "Max Reattacks / Low Battery"
    TRANSIT_TO_AREA --> RTB_LAND: "Low Battery / Abort"
    INIT --> EMERGENCY_LAND: "Critical Fault"
    TAKEOFF --> EMERGENCY_LAND: "Critical Fault"
    TRANSIT_TO_AREA --> EMERGENCY_LAND: "Critical Fault"
    AREA_SEARCH --> EMERGENCY_LAND: "Critical Fault"
    REATTACK_CLIMB --> EMERGENCY_LAND: "Critical Fault"
```

### 2.2 Navigation Supervisor FSM (ArduCopter EKF3 Source Sets)

```mermaid
stateDiagram-v2
    [*] --> NAV_GNSS_PRIMARY
    NAV_GNSS_PRIMARY --> NAV_GNSS_SUSPECT: "Sats < 6 OR HDOP > 2.5 OR\n|v_gps - v_of| > 3.0 m/s OR\nGPS-WildNav err > 45 m"
    NAV_GNSS_SUSPECT --> NAV_GNSS_PRIMARY: "GNSS Clean > 3.0 s"
    NAV_GNSS_SUSPECT --> NAV_MAP_AIDED: "Fault > 1.5 s + WildNav Valid"
    NAV_GNSS_SUSPECT --> NAV_DEAD_RECKONING: "Fault > 1.5 s + No WildNav"
    NAV_DEAD_RECKONING --> NAV_MAP_AIDED: "2 Consecutive WildNav Fixes"
    NAV_MAP_AIDED --> NAV_DEAD_RECKONING: "No WildNav Fix > 15 s"
    NAV_MAP_AIDED --> NAV_GNSS_PRIMARY: "GNSS Clean > 12 s + Velocity & Pos Match"
    NAV_DEAD_RECKONING --> NAV_GNSS_PRIMARY: "GNSS Clean > 12 s + Velocity Match"
    NAV_DEAD_RECKONING --> NAV_ATTITUDE_ONLY: "OptFlow Quality < 30% > 5 s"
    NAV_ATTITUDE_ONLY --> NAV_DEAD_RECKONING: "OptFlow Restored"
```

Соответствие режимам ArduCopter EKF3:
- `EK3_SRC1` (`NAV_GNSS_PRIMARY`, `NAV_GNSS_SUSPECT`): `POSXY=GPS`, `VELXY=GPS`, `POSZ=Baro`, `YAW=Compass/GSF`.
- `EK3_SRC2` (`NAV_MAP_AIDED`): `POSXY=ExtNav (WildNav VISION_POSITION_ESTIMATE)`, `VELXY=OpticalFlow`, `POSZ=RangeFinder/Baro`, `YAW=Compass/GSF`.
- `EK3_SRC3` (`NAV_DEAD_RECKONING`): `POSXY=None`, `VELXY=OpticalFlow`, `POSZ=RangeFinder/Baro`, `YAW=Compass/GSF`.

---

## 3. Профили NPU и камер (RK3588 и RK3576)

Оба профиля описаны в `configs/unified.rk3588.json` и `configs/unified.rk3576.json` и согласованы с `configs/runtime.rk3588.json` / `configs/runtime.rk3576.json`:

| Фаза миссии | RK3588 (3 ядра NPU) | RK3576 (2 ядра NPU) |
| :--- | :--- | :--- |
| `TRANSIT_TO_AREA` | `CORE_1/2`: WildNav (`SuperPoint + LightGlue`, 1 Гц при No-GNSS / 0.3 Гц anti-spoof); `CORE_0`: idle | `CORE_1`: WildNav (0.5–1 Гц); `CORE_0`: idle |
| `AREA_SEARCH` / `TARGET_VERIFY` | `CORE_0`: `yolov7_tiny_cap.rknn` (10 FPS); `CORE_1/2`: WildNav (1 Гц) | `CORE_0`: `yolov7_tiny_cap.rknn` (5–8 FPS); `CORE_1`: WildNav (0.5 Гц) |
| `TERMINAL_TRACK_PN` | `CORE_0`: `lighttrack_update` (30 FPS); `CORE_1`: `lighttrack_init` (template); **WildNav на паузе** | `CORE_0`: `x_model_normal.rknn` (30 FPS); `CORE_1`: `z_model_normal.rknn`; **WildNav на паузе** |

---

## 4. Структура программного пакета (`unified_autonomy/`)

Реализовано кроссплатформенное ядро (чистый Python 3.9+ без жёстких зависимостей от ROS 2 / RKNN, пригодное для разработки и верификации на macOS с последующим подключением ROS 2 / MAVLink / C++ адаптеров):

- `unified_autonomy/types.py` — перечисления состояний (`MissionState`, `NavState`, `OAPolicy`, `ControlSlot`, `EkfSourceSet`, `CommsState`, `TaskType`) и датаклассы телеметрии/команд.
- `unified_autonomy/config.py` — загрузка профилей `unified.rk3588.json` и `unified.rk3576.json`.
- `unified_autonomy/nav_supervisor.py` — `NavigationSupervisorFSM` (антиподавление, антиспуфинг, гейт Махаланобиса для WildNav, динамическая ковариация `VISION_POSITION_ESTIMATE`, гистерезис переключения `EK3_SRC1/2/3`).
- `unified_autonomy/oa_policy.py` — `ObstacleAvoidancePolicySupervisor` (`FULL` / `SOFT_CORRIDOR` / `INHIBIT_FRONT`).
- `unified_autonomy/target_acquisition.py` — `TargetAcquisitionPipeline` (`YOLOv7-tiny RKNN` → фильтрация классов/уверенности → `K-из-N` подтверждение → гео-кластеризация `15 м` → ROI для `LightTrack`).
- `unified_autonomy/swarm_bridge.py` — `SwarmMissionBridge` (гибридный CBBA для `AREA_SECTOR` + `POINT_TARGET`, `TARGET_CLAIMED` и `COMMS_ISOLATED`).
- `unified_autonomy/arbiter.py` — `FlightCommandArbiter` (единый владелец MAVLink, bumpless handoff, watchdog `200 мс` → `SAFE_HOLD`).
- `unified_autonomy/mission_hfsm.py` — `MissionHFSM` и оркестратор `UnifiedAutonomyRuntime`.
- `unified_autonomy/sim_runner.py` — автономный симулятор полного сценария на macOS (рой + GNSS → спуфинг/подавление → WildNav + OptFlow → уклонение → YOLO-RKNN → LightTrack + PN + ре-атака).

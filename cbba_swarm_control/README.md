# CBBA Swarm Control (ROS 2 Humble + AeroStack2)

Децентрализованное распределение задач и автономный облёт полигона `2×2 км` роем дронов на базе алгоритма **CBBA (Consensus-Based Bundle Algorithm)** с эшелонированием по высоте, баустрофедонами по ячейкам Вороного и отказоустойчивым перераспределением секторов при потере дрона.

## Структура
- `cbba_msgs/` — ROS 2 сообщение `CbbaPacket.msg` (ставки, победители, логические `timestamps`, `boot_time_ns`, `seq_num`).
- `cbba_control/cbba_control/decentralized_node.py` — основной узел CBBA (`cbba_node`).
- `cbba_control/test/test_cbba_logic.py` — юнит-тесты и симуляция сходимости 10 дронов + спасение секторов при отказе.
- `start_sim.bash`, `start_all.bash`, `stop_all.bash` — запуск симуляции Gazebo/AS2, роя и остановка.
- `live_plot.py` — 2D-радар траекторий роя в реальном времени.
- `cyclonedds.xml` — конфигурация CycloneDDS для 10+ узлов.
- `sim_config/` — конфиги `world_swarm.yaml`, `config.yaml`, `pid_speed_controller.yaml` для 10-дронной симуляции.
- `cbba_sim_verify.png` — подтверждённые траектории живого прогона 10 дронов в Gazebo.

## Сборка и запуск (в ROS 2 workspace `aerostack2_ws`)
```bash
cd ~/aerostack2_ws
source /opt/ros/humble/setup.bash
colcon build --packages-select cbba_msgs cbba_control
source install/setup.bash

# 1. Симуляция Gazebo + AeroStack2 (10 дронов)
./src/cbba_swarm_control/start_sim.bash 10

# 2. Децентрализованные узлы CBBA
./src/cbba_swarm_control/start_all.bash 10

# 3. Остановка
./src/cbba_swarm_control/stop_all.bash
```

## Юнит-тесты (без ROS 2)
```bash
pytest -v cbba_control/test/test_cbba_logic.py
```

## Подтверждено в живой симуляции Gazebo (10 дронов)
- Сходимость CBBA: **28.98 с** сим-времени, **100% согласие** (`33/35` секторов распределены без дублей).
- Полёт при `RTF ≈ 0.40–0.42`: штатный взлёт всех 10 дронов на эшелоны `1.5..15.0 м`, дальность 530–987 м, ноль ложных стагнаций.
- Тест отказа (`SIGTERM` на `drone3`): экстренная посадка до `z = 0.00 м` за 13.5 с сим-времени и перехват его секторов выжившими дронами.

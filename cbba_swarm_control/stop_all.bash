#!/bin/bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"

echo "=========================================="
echo "ТОТАЛЬНАЯ ОЧИСТКА: Уничтожение всех систем"
echo "=========================================="

# 1. Убиваем интеллект (Python-узлы CBBA)
echo "[1/3] Уничтожение слоев логики..."
pkill -9 -f "cbba_control/cbba_node" 2>/dev/null || true
pkill -9 -f "ros2 run cbba_control cbba_node" 2>/dev/null || true
pkill -9 -f "_ros2cli_daemon" 2>/dev/null || true

# 2. Вызываем скрипт остановки tmux из project_gazebo (до остановки gazebo)
echo "[2/3] Очистка сессий tmux..."
if [ -d "${WS_DIR}/src/project_gazebo" ]; then
    (cd "${WS_DIR}/src/project_gazebo" && ./stop.bash)
fi

# 3. Убиваем физику Gazebo и мосты (точечными шаблонами, не задевая gzip/сторонний ruby)
echo "[3/3] Остановка физического движка Gazebo..."
pkill -9 -f "gz sim" 2>/dev/null || true
pkill -9 -f "ign gazebo" 2>/dev/null || true
pkill -9 -f "ros_gz_bridge" 2>/dev/null || true

echo "=========================================="
echo "Система полностью выключена. Память очищена."


#!/bin/bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"

if [ -f "${WS_DIR}/install/setup.bash" ]; then
    source "${WS_DIR}/install/setup.bash"
fi

export PYTHONUNBUFFERED=1
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp

# Заставляем ROS 2 использовать расширенные лимиты из нашего XML
export CYCLONEDDS_URI="file://${SCRIPT_DIR}/cyclonedds.xml"

SWARM_SIZE="${1:-10}"
echo "Запуск интеллекта роя ($SWARM_SIZE узлов)..."

pkill -f "cbba_control/cbba_node" 2>/dev/null || true

PIDS=()

cleanup() {
    echo -e '\nОстановка...'
    if [ ${#PIDS[@]} -gt 0 ]; then
        kill "${PIDS[@]}" 2>/dev/null || true
        wait "${PIDS[@]}" 2>/dev/null || true
    fi
    exit 0
}

trap cleanup SIGINT SIGTERM

for ((i=0; i<SWARM_SIZE; i++))
do
    ros2 run cbba_control cbba_node "drone$i" "$SWARM_SIZE" &
    PIDS+=($!)
    sleep 0.5  # Пауза для плавного подключения узлов
done

wait

#!/bin/bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"

echo "ЗАПУСК БЭКЕНДА: Инициализация Gazebo и AS2"

if [ -f "${WS_DIR}/install/setup.bash" ]; then
    source "${WS_DIR}/install/setup.bash"
fi

export PYTHONUNBUFFERED=1
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI="file://${SCRIPT_DIR}/cyclonedds.xml"

SWARM_SIZE="${1:-10}"
DRONES=""
for ((i=0; i<SWARM_SIZE; i++)); do
    if [ -n "$DRONES" ]; then
        DRONES="${DRONES},drone${i}"
    else
        DRONES="drone${i}"
    fi
done

cd "${WS_DIR}/src/project_gazebo" || exit 1
./launch_as2.bash -m -n "$DRONES"

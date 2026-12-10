#!/usr/bin/env python3

import rclpy
import threading
from as2_python_api.drone_interface import DroneInterface

def run_mission(drone_id, takeoff_height):
    print(f"[{drone_id}] Инициализация...")
    drone = DroneInterface(drone_id, use_sim_time=True, verbose=False)
    try:
        # 1. Арминг (включение моторов)
        print(f"[{drone_id}] Арминг...")
        drone.arm()

        # 2. Переход в режим OFFBOARD (управление от скрипта)
        drone.offboard()

        # 3. Взлет
        print(f"[{drone_id}] Взлет на {takeoff_height} метров...")
        drone.takeoff(takeoff_height, speed=1.0)

        print(f"[{drone_id}] Целевая высота достигнута!")

        # 4. Посадка (закомментируйте, если хотите, чтобы они висели в воздухе)
        # print(f"[{drone_id}] Посадка...")
        # drone.land(speed=0.5)
        # drone.disarm()
    finally:
        drone.shutdown()

if __name__ == '__main__':
    rclpy.init()

    # Запускаем миссии в параллельных потоках, чтобы дроны взлетали одновременно
    thread_0 = threading.Thread(target=run_mission, args=('drone0', 2.0))
    thread_1 = threading.Thread(target=run_mission, args=('drone1', 4.0))

    thread_0.start()
    thread_1.start()

    thread_0.join()
    thread_1.join()

    rclpy.shutdown()
    print("Миссия завершена.")


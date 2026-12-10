#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from rclpy.utilities import remove_ros_args
from geometry_msgs.msg import PoseStamped
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import threading
import datetime
import os
import sys

class SwarmPlotter(Node):
    def __init__(self, swarm_size):
        super().__init__('swarm_plotter')
        self.swarm_size = swarm_size
        self.get_logger().info(f"Инициализация 2D радара (Ожидается дронов: {self.swarm_size})...")
        
        # Настройка QoS для чтения сырых данных автопилота
        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )
        
        # Динамические структуры данных для любого количества дронов
        self.lock = threading.Lock()
        self.x_data = {}
        self.y_data = {}
        self.colors = {}
        
        # Расширенная палитра для роя
        color_palette = ['red', 'green', 'blue', 'orange', 'purple', 'cyan', 'magenta', 'brown', 'pink', 'olive']

        # Автоматическая генерация подписчиков и массивов
        for i in range(self.swarm_size):
            d_id = f'drone{i}'
            self.x_data[d_id] = []
            self.y_data[d_id] = []
            # Безопасное присвоение цвета (даже если дронов больше, чем цветов в палитре)
            self.colors[d_id] = color_palette[i % len(color_palette)]

            self.create_subscription(
                PoseStamped,
                f'/{d_id}/self_localization/pose',
                # Используем default argument в лямбде, чтобы избежать проблемы позднего связывания
                lambda msg, did=d_id: self.pose_callback(msg, did),
                qos_profile
            )

    def pose_callback(self, msg, d_id):
        # Сохраняем каждую точку маршрута потокобезопасно
        with self.lock:
            self.x_data[d_id].append(msg.pose.position.x)
            self.y_data[d_id].append(msg.pose.position.y)

def main(args=None):
    rclpy.init(args=args)

    # Парсинг размера роя из аргументов (по умолчанию 10)
    cli_args = remove_ros_args(sys.argv)
    swarm_size = int(cli_args[1]) if len(cli_args) > 1 else 10
    node = SwarmPlotter(swarm_size)

    # Запускаем прослушивание ROS 2 в фоновом потоке
    spin_thread = threading.Thread(target=rclpy.spin, args=(node,))
    spin_thread.daemon = True
    spin_thread.start()

    # НАСТРОЙКА ГРАФИКА MATPLOTLIB
    fig, ax = plt.subplots(figsize=(10, 10))
    fig.canvas.manager.set_window_title(f'Децентрализованный Рой - {swarm_size} узлов')
    
    ax.set_xlabel('Ось X [метры]')
    ax.set_ylabel('Ось Y [метры]')
    ax.grid(True, linestyle='--', alpha=0.6)
    
    # Жестко задаем границы полигона (-1050..1050 м)
    ax.set_xlim(-1050, 1050)
    ax.set_ylim(-1050, 1050)

    # Динамическая инициализация пустых линий на основе собранных данных
    lines = {}
    for d_id in node.x_data.keys():
        line, = ax.plot([], [], label=d_id, color=node.colors[d_id], linewidth=1.5)
        lines[d_id] = line

    ax.legend(loc='upper right')

    # Функция обновления кадров анимации
    def update(frame):
        with node.lock:
            snapshots = {d_id: (list(node.x_data[d_id]), list(node.y_data[d_id])) for d_id in lines.keys()}
        for d_id, (xs, ys) in snapshots.items():
            lines[d_id].set_data(xs, ys)
        return tuple(lines.values())

    # Запуск живой анимации (интервал 200мс = 5 Гц)
    ani = animation.FuncAnimation(fig, update, interval=200, blit=True, cache_frame_data=False)

    try:
        # Открытие окна
        plt.show()
    except KeyboardInterrupt:
        pass
    finally:
        # === АВТОСОХРАНЕНИЕ ===
        update(None)
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        filename = f"baseline_{swarm_size}_drones_{timestamp}.png"
        script_dir = os.path.dirname(os.path.abspath(__file__))
        filepath = os.path.join(script_dir, filename)
        
        node.get_logger().info(f"\n[ОТЧЕТ] Рендер итоговой карты в файл: {filepath}")
        fig.savefig(filepath, dpi=300, bbox_inches='tight')
        
        node.get_logger().info("График сохранен. Система остановлена.")
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()
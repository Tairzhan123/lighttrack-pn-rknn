#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from as2_python_api.drone_interface import DroneInterface
from as2_python_api.modules.motion_reference_handler_module import MotionReferenceHandlerModule
from cbba_msgs.msg import CbbaPacket
from sensor_msgs.msg import BatteryState
from geometry_msgs.msg import PointStamped, TwistStamped
import time
from rclpy.duration import Duration
import math
import threading
import numpy as np
from scipy.cluster.vq import kmeans, vq
import warnings
import signal
import sys
import os

warnings.filterwarnings("ignore", category=UserWarning)

def _get_drone_idx(d_id):
    """
    БЕЗОПАСНЫЙ ПАРСЕР: Хелпер для числового сравнения тай-брейков.
    Защищает узел от краша (ValueError), если имя дрона не соответствует формату 'droneX'.
    """
    if d_id.startswith('drone'):
        try:
            return int(d_id.replace('drone', ''))
        except ValueError:
            return 9999
    return 9999

class DecentralizedSwarmNode(Node):
    def __init__(self, drone_id, swarm_size):
        super().__init__(f'{drone_id}_cbba_logic')
        self.drone_id = drone_id

        # ==========================================
        # НАСТРОЙКИ СИСТЕМЫ
        # ==========================================
        self.PENALTY_BASE = 1000.0
        self.PENALTY_MULTIPLIER_FAIR = 200.0
        self.PENALTY_MULTIPLIER_EXTRA = 400.0
        self.MAX_PENALTY_RATIO = 0.7
        self.SCORE_DIST_WEIGHT = 50.0

        self.JUMP_FACTOR = 2.5 

        self.BATTERY_OPTIMAL = 70.0
        self.BATTERY_CRITICAL = 15.0

        self.STATE_WAITING = 0
        self.STATE_BIDDING = 2
        self.STATE_READY = 3
        self.STATE_EXECUTING = 4
        self.STATE_EMERGENCY = 5
        self.STATE_DONE = 6
        self.STATE_SYNC_DEATH = 7
        # ==========================================

        self.drone_idx = _get_drone_idx(self.drone_id)
        if self.drone_idx == 9999:
            self.get_logger().error(
                f"[{self.drone_id}] НЕ УДАЛОСЬ РАЗОБРАТЬ ЧИСЛОВОЙ ИНДЕКС ИЗ ID! "
                f"Fail-fast: завершение работы узла (некорректный drone_id)."
            )
            sys.exit(1)

        self.flight_altitude = 3.0
        self.get_logger().info(f"[{self.drone_id}] Назначен рабочий эшелон: {self.flight_altitude} м.")

        # ==========================================
        # НАСТРОЙКИ APF (ПОТЕНЦИАЛЬНЫЕ ПОЛЯ)
        # ==========================================
        self.K_ATT = 1.0
        self.K_REP = 5.0
        self.SAFE_DIST = 1.5
        self.GNRON_MIN_REF = 3.0 
        self.MAX_SPEED = 2.0
        
        self.peers_positions = {}
        self.peers_velocities = {}

        # ГИБРИД: Расщепление телеметрии на два легковесных топика (PointStamped + TwistStamped)
        # Это позволяет отказаться от тяжелого Odometry, экономя пропускную способность DDS.
        self.telemetry_pos_pub = self.create_publisher(PointStamped, '/swarm/telemetry/position', 10)
        self.telemetry_pos_sub = self.create_subscription(PointStamped, '/swarm/telemetry/position', self.telemetry_pos_callback, 10)

        self.telemetry_vel_pub = self.create_publisher(TwistStamped, '/swarm/telemetry/velocity', 10)
        self.telemetry_vel_sub = self.create_subscription(TwistStamped, '/swarm/telemetry/velocity', self.telemetry_vel_callback, 10)

        # Подписка на ЛОКАЛЬНЫЙ топик скорости EKF для идеальной математики уклонения
        self.current_velocity = np.zeros(3)
        self.velocity_sub = self.create_subscription(
            TwistStamped,
            f'/{self.drone_id}/self_localization/twist',
            self.velocity_callback,
            10
        )
        # ==========================================

        self.expected_peers = swarm_size
        self.replan_count = 0
        self.MAX_REPLANS = swarm_size + 2
        self.bidding_start_time = None

        # ИНТЕГРИРОВАНО: Тайм-аут консенсуса 20с (консервативный подход для распределенных систем)
        self.bidding_timeout = 20.0

        self.get_logger().info(f"[{self.drone_id}] Инициализация ПРОТОКОЛА ФЕНИКС (PointStamped+Odometry). Ожидается дронов: {self.expected_peers}")

        self.drone = DroneInterface(drone_id, use_sim_time=True, verbose=False)
        self.drone.motion_ref_handler = MotionReferenceHandlerModule(self.drone)
        self.consensus_pub = self.create_publisher(CbbaPacket, '/swarm/consensus', 10)
        self.consensus_sub = self.create_subscription(CbbaPacket, '/swarm/consensus', self.consensus_callback, 10)

        self.current_battery = 100.0

        # ==========================================
        # ТЕСТОВЫЙ БЛОК: СИМУЛЯЦИЯ БАТАРЕИ
        # ==========================================
        self.simulate_battery = False
        if self.drone_id == 'drone3':
            self.simulate_battery = True
            self.current_battery = 20.0
            self.get_logger().warn(f"[{self.drone_id}] ТЕСТ: Батарея заморожена на {self.current_battery}%")
        elif self.drone_id == 'drone6':
            self.simulate_battery = True
            self.current_battery = 40.0
            self.get_logger().warn(f"[{self.drone_id}] ТЕСТ: Батарея заморожена на {self.current_battery}%")
        elif self.drone_id == 'drone8':
            self.simulate_battery = True
            self.current_battery = 80.0
            self.get_logger().warn(f"[{self.drone_id}] ТЕСТ: Батарея заморожена на {self.current_battery}%")
        # ==========================================

        self.battery_sub = self.create_subscription(
            BatteryState,
            f'/{self.drone_id}/sensor_measurements/battery',
            self.battery_callback,
            10
        )

        self.current_state = self.STATE_WAITING
        self.peer_states = {self.drone_id: self.current_state}

        self.boot_time = self.get_clock().now().nanoseconds / 1e9
        self.last_heartbeat = {}
        self.dead_peers = set()

        self.mission_thread = None
        self.abort_mission_event = threading.Event()
        self.emergency_land_triggered = False
        self.already_landing = False

        self.watchdog_timer = self.create_timer(1.0, self.watchdog_loop)

        self.poly_x_min = -20.0
        self.poly_x_max = 21.0
        self.poly_y_min = -20.0
        self.poly_y_max = 21.0

        width = self.poly_x_max - self.poly_x_min
        height = self.poly_y_max - self.poly_y_min
        self.map_diagonal = math.hypot(width, height)
        self.BASE_SCORE = (self.map_diagonal * self.SCORE_DIST_WEIGHT) + 5000.0

        self.BID_MARGIN = self.BASE_SCORE * 0.01

        total_area = width * height
        sector_capacity = 35.0

        raw_tasks = total_area / sector_capacity
        self.num_tasks = math.ceil(raw_tasks)

        avg_cell_span = math.sqrt(total_area / self.num_tasks)
        self.MAX_BUNDLE_JUMP = avg_cell_span * self.JUMP_FACTOR
        self.get_logger().info(
            f"[{self.drone_id}] MAX_BUNDLE_JUMP={self.MAX_BUNDLE_JUMP:.1f}м "
            f"(характ. размер сектора={avg_cell_span:.1f}м x JUMP_FACTOR={self.JUMP_FACTOR})"
        )

        self.task_ids = list(range(self.num_tasks))
        self.my_bids = [0.0] * self.num_tasks
        self.winning_agents = ["none"] * self.num_tasks

        self.max_tasks_per_drone = max(15, self.num_tasks)
        self.fair_share = max(1, self.num_tasks // self.expected_peers)

        self.bundle = []
        self.anchor_position = None
        self.exec_start_time = None
        self.lock = threading.RLock()

        self.generate_voronoi_cells()

        self.stable_ticks = 0
        self.wait_ticks = 0

        self.timer = self.create_timer(0.5, self.main_loop)

    def telemetry_pos_callback(self, msg):
        drone_id = msg.header.frame_id
        if drone_id == self.drone_id:
            return
        with self.lock:
            if drone_id in self.dead_peers:
                return
            self.peers_positions[drone_id] = np.array([msg.point.x, msg.point.y, msg.point.z])

    def telemetry_vel_callback(self, msg):
        drone_id = msg.header.frame_id
        if drone_id == self.drone_id:
            return
        with self.lock:
            if drone_id in self.dead_peers:
                return
            self.peers_velocities[drone_id] = np.array([msg.twist.linear.x, msg.twist.linear.y, msg.twist.linear.z])

    def velocity_callback(self, msg):
        with self.lock:
            self.current_velocity = np.array([
                msg.twist.linear.x, msg.twist.linear.y, msg.twist.linear.z
            ])

    def battery_callback(self, msg):
        with self.lock:
            if getattr(self, 'simulate_battery', False):
                return

            if 0.0 <= msg.percentage <= 1.0:
                self.current_battery = msg.percentage * 100.0
            else:
                self.current_battery = max(0.0, min(100.0, float(msg.percentage)))

    def generate_voronoi_cells(self):
        grid_x, grid_y = np.mgrid[self.poly_x_min:self.poly_x_max:1.0, self.poly_y_min:self.poly_y_max:1.0]
        self.grid_points = np.vstack((grid_x.flatten(), grid_y.flatten())).T
        np.random.seed(42)
        self.task_locations, _ = kmeans(self.grid_points, self.num_tasks)
        self.point_labels, _ = vq(self.grid_points, self.task_locations)

    def check_emergency(self):
        with self.lock:
            if self.current_battery < self.BATTERY_CRITICAL and self.current_state != self.STATE_EMERGENCY:
                self.get_logger().error(f"[{self.drone_id}] КРИТИЧЕСКИЙ ЗАРЯД ({self.current_battery:.0f}%). ПЕРЕХОД В EMERGENCY!")
                self.current_state = self.STATE_EMERGENCY
                self.emergency_land_triggered = True

                self.bundle.clear()

                for i in range(self.num_tasks):
                    if self.winning_agents[i] == self.drone_id:
                        self.my_bids[i] = 0.0
                        self.winning_agents[i] = "none"

    def watchdog_loop(self):
        with self.lock:
            if self.current_state in (self.STATE_WAITING, self.STATE_DONE, self.STATE_EMERGENCY):
                return

            current_time = self.get_clock().now().nanoseconds / 1e9

            if current_time - self.boot_time < 10.0:
                return

            for peer_id in list(self.peer_states.keys()):
                if peer_id == self.drone_id or peer_id in self.dead_peers:
                    continue

                last_seen = self.last_heartbeat.get(peer_id, self.boot_time)
                peer_state = self.peer_states.get(peer_id, self.STATE_WAITING)

                is_timeout = (current_time - last_seen > 15.0)
                is_emergency = (peer_state == self.STATE_EMERGENCY)

                if is_timeout or is_emergency:
                    reason = "ТАЙМАУТ СЕТИ" if is_timeout else "EMERGENCY СТАТУС"
                    self.get_logger().error(f"[{self.drone_id}] WATCHDOG: {peer_id} выбыл ({reason}). Инициирую спасение.")
                    self.dead_peers.add(peer_id)
                    self.handle_peer_death(peer_id)

    def handle_peer_death(self, dead_id):
        if self.current_state != self.STATE_SYNC_DEATH:
            self.replan_count += 1

        if self.replan_count > self.MAX_REPLANS:
            self.get_logger().error(f"[{self.drone_id}] Превышен лимит перепланировок. Инициирую посадку.")
            self.current_state = self.STATE_EMERGENCY
            self.abort_mission_event.set()
            self.emergency_land_triggered = True
            return

        active_peers_list = [p for p in list(self.peer_states.keys()) if p not in self.dead_peers and p != self.drone_id]
        self.expected_peers = len(active_peers_list) + 1

        self.fair_share = max(1, self.num_tasks // self.expected_peers)

        self.get_logger().warn(f"[{self.drone_id}] УЗЕЛ {dead_id} МЕРТВ. Переход в режим ожидания роя (STATE_SYNC_DEATH).")
        self.current_state = self.STATE_SYNC_DEATH
        self.stable_ticks = 0

        curr_pos = self.drone.position
        if curr_pos is not None and len(curr_pos) >= 2:
            self.anchor_position = [curr_pos[0], curr_pos[1]]

        changed_anything = False
        with self.lock:
            for i in range(self.num_tasks):
                if self.winning_agents[i] == dead_id:
                    self.my_bids[i] = 0.0
                    self.winning_agents[i] = "none"
                    changed_anything = True

        if changed_anything or self.current_state == self.STATE_SYNC_DEATH:
            self.broadcast_packet()

    def build_bundle(self):
        curr_pos = self.drone.position
        if curr_pos is not None and len(curr_pos) >= 2:
            self.anchor_position = [curr_pos[0], curr_pos[1]]
        elif self.anchor_position is None:
            return False

        bundle_changed = False

        cut_idx = -1
        for i, t in enumerate(self.bundle):
            if self.winning_agents[t] != self.drone_id:
                cut_idx = i
                break

        if cut_idx != -1:
            dropped_tasks = self.bundle[cut_idx:]
            self.bundle = self.bundle[:cut_idx]
            for t in dropped_tasks:
                if self.winning_agents[t] == self.drone_id:
                    self.my_bids[t] = 0.0
                    self.winning_agents[t] = "none"
            bundle_changed = True

        original_len = len(self.bundle)
        self.bundle = [t for t in self.bundle if self.winning_agents[t] == self.drone_id]
        if len(self.bundle) < original_len:
            bundle_changed = True

        while len(self.bundle) < self.max_tasks_per_drone:
            best_task = -1
            best_score = -float('inf')

            if not self.bundle:
                tail_loc = [self.anchor_position[0], self.anchor_position[1]]
            else:
                last_task = self.bundle[-1]
                tail_loc = self.task_locations[last_task]

            for j in self.task_ids:
                if self.winning_agents[j] != self.drone_id:
                    dist = math.hypot(self.task_locations[j][0] - tail_loc[0],
                                      self.task_locations[j][1] - tail_loc[1])

                    if self.bundle and dist > self.MAX_BUNDLE_JUMP:
                        continue

                    current_workload = len(self.bundle)

                    if self.expected_peers <= 1:
                        base_penalty = 0.0
                    else:
                        if current_workload < self.fair_share:
                            base_penalty = (current_workload ** 2) * self.PENALTY_MULTIPLIER_FAIR * 0.5
                        else:
                            extra = current_workload - self.fair_share
                            base_penalty = self.PENALTY_BASE + (extra ** 2) * self.PENALTY_MULTIPLIER_EXTRA * 0.5

                    if self.current_battery >= self.BATTERY_OPTIMAL:
                        battery_factor = 1.0
                    else:
                        spread = self.BATTERY_OPTIMAL - self.BATTERY_CRITICAL
                        battery_factor = 1.0 + ((self.BATTERY_OPTIMAL - self.current_battery) / spread) * 4.0

                    actual_penalty = base_penalty * battery_factor

                    max_allowed_penalty = self.BASE_SCORE * self.MAX_PENALTY_RATIO
                    if actual_penalty > max_allowed_penalty:
                        actual_penalty = max_allowed_penalty

                    score = self.BASE_SCORE - (dist * self.SCORE_DIST_WEIGHT) - actual_penalty

                    if len(self.bundle) > 0:
                        prev_task = self.bundle[-1]
                        prev_score = self.my_bids[prev_task]
                        if score >= prev_score:
                            score = prev_score - 0.1

                    margin = 0.1 if self.winning_agents[j] == "none" else self.BID_MARGIN

                    if score > self.my_bids[j] + margin:
                        if score > best_score:
                            best_score = score
                            best_task = j

            if best_task != -1:
                self.bundle.append(best_task)
                self.my_bids[best_task] = best_score
                self.winning_agents[best_task] = self.drone_id
                bundle_changed = True
                self.get_logger().info(f"[{self.drone_id}] СТАВКА: Беру сектор {best_task} за {best_score:.1f} баллов.")
            else:
                break

        return bundle_changed

    def broadcast_packet(self):
        msg = CbbaPacket()
        msg.bidder_id = self.drone_id
        msg.task_ids = self.task_ids
        msg.prices = self.my_bids
        msg.winners = self.winning_agents
        msg.state = self.current_state
        msg.proposed_tasks = self.num_tasks
        self.consensus_pub.publish(msg)

    def main_loop(self):
        self.check_emergency()

        if self.emergency_land_triggered:
            if not self.already_landing:
                self.get_logger().error(f"[{self.drone_id}] ВЫПОЛНЯЮ ЭКСТРЕННУЮ ПОСАДКУ.")
                self.already_landing = True
                self.abort_mission_event.set()
                self.broadcast_packet()
                try:
                    self.drone.land(speed=0.5)
                except Exception as e:
                    pass
            return

        with self.lock:
            if self.current_state in (self.STATE_EXECUTING, self.STATE_EMERGENCY, self.STATE_DONE):

                if self.current_state in (self.STATE_EMERGENCY, self.STATE_DONE):
                    if not hasattr(self, 'beacon_ticks'):
                        self.beacon_ticks = 0
                    self.beacon_ticks += 1
                    if self.beacon_ticks % 4 == 0:
                        self.broadcast_packet()
                    return

                if not hasattr(self, 'exec_ticks'):
                    self.exec_ticks = 0
                self.exec_ticks += 1
                if self.exec_ticks % 4 == 0:
                    self.broadcast_packet()

                if not self.emergency_land_triggered:
                    if self.mission_thread is None:
                        if len(self.bundle) > 0:
                            self.get_logger().warn(f"[{self.drone_id}] Инициализация рабочего потока...")
                            self.mission_thread = threading.Thread(target=self.execute_mission)
                            self.mission_thread.start()
                        else:
                            self.get_logger().info(f"[{self.drone_id}] Нет выигранных задач. Остаюсь на базе (Переход в STATE_DONE).")
                            self.current_state = self.STATE_DONE
                            self.broadcast_packet()
                    elif not self.mission_thread.is_alive() and self.current_state == self.STATE_EXECUTING:
                        self.get_logger().error(f"[{self.drone_id}] Рабочий поток внезапно завершился (сбой)! ПЕРЕХОД В EMERGENCY.")
                        self.current_state = self.STATE_EMERGENCY
                        self.emergency_land_triggered = True
                return

            if self.current_state == self.STATE_WAITING:
                if self.anchor_position is None:
                    pos = self.drone.position
                    if pos is not None and len(pos) >= 2 and (pos[0] != 0.0 or pos[1] != 0.0):
                        if not np.isnan(pos).any():
                            self.anchor_position = [pos[0], pos[1]]
                            self.get_logger().info(f"[{self.drone_id}] Локализация успешна: X:{pos[0]:.2f}, Y:{pos[1]:.2f}")
                    else:
                        self.wait_ticks += 1
                        if self.wait_ticks % 4 == 0:
                            self.get_logger().info(f"[{self.drone_id}] Ожидание GPS/Odometry...")
                        return

                self.broadcast_packet()
                self.wait_ticks += 1
                if self.wait_ticks % 4 == 0:
                    self.get_logger().info(f"[{self.drone_id}] Ожидание сети... {len(self.peer_states)}/{self.expected_peers}")

                if len(self.peer_states) >= self.expected_peers:
                    self.get_logger().info(f"[{self.drone_id}] СЕТЬ СОБРАНА. Аукцион стартовал.")
                    self.current_state = self.STATE_BIDDING
                return

            if self.current_state == self.STATE_SYNC_DEATH:
                self.broadcast_packet()

                all_know_death = True
                active_peers_list = [p for p in list(self.peer_states.keys()) if p not in self.dead_peers and p != self.drone_id]

                for peer_id in active_peers_list:
                    state = self.peer_states.get(peer_id, self.STATE_WAITING)
                    if state not in (self.STATE_SYNC_DEATH, self.STATE_BIDDING, self.STATE_DONE,
                                      self.STATE_EMERGENCY, self.STATE_EXECUTING, self.STATE_READY):
                        all_know_death = False
                        break

                if all_know_death:
                    self.get_logger().info(f"[{self.drone_id}] РОЙ СИНХРОНИЗИРОВАН. Все подтвердили потерю. СТАРТ АУКЦИОНА!")
                    self.current_state = self.STATE_BIDDING
                    self.bidding_start_time = None
                    self.stable_ticks = 0
                    self.broadcast_packet()
                return

            if self.current_state == self.STATE_BIDDING:
                if self.bidding_start_time is None:
                    self.bidding_start_time = self.get_clock().now().nanoseconds / 1e9

                current_time = self.get_clock().now().nanoseconds / 1e9
                if current_time - self.bidding_start_time > self.bidding_timeout:
                    self.get_logger().warn(f"[{self.drone_id}] ТАЙМАУТ ТОРГОВ ({self.bidding_timeout}с)! Фиксирую план.")
                    active_count = sum(1 for p in self.peer_states if p != self.drone_id and p not in self.dead_peers)
                    self.expected_peers = max(1, active_count + 1)
                    self.fair_share = max(1, self.num_tasks // self.expected_peers)
                    self.current_state = self.STATE_READY
                    self.bidding_start_time = None
                    self.broadcast_packet()
                    return

                changed = self.build_bundle()
                if changed:
                    self.stable_ticks = 0
                else:
                    self.stable_ticks += 1

                if self.stable_ticks >= 10:
                    self.current_state = self.STATE_READY
                    self.bidding_start_time = None
                self.broadcast_packet()
                return

            if self.current_state == self.STATE_READY:
                self.broadcast_packet()

                all_ready = True
                for peer_id, state in self.peer_states.items():
                    if peer_id not in self.dead_peers and state not in (self.STATE_READY, self.STATE_DONE):
                        all_ready = False
                        break

                active_peers_count = sum(1 for p in self.peer_states if p != self.drone_id and p not in self.dead_peers) + 1

                if all_ready and active_peers_count >= self.expected_peers:
                    self.get_logger().info(f"[{self.drone_id}] КОНСЕНСУС ДОСТИГНУТ! ВЗЛЕТ/ПРОДОЛЖЕНИЕ ПОЛЕТА!")
                    self.get_logger().info(f"[{self.drone_id}] Продолжение миссии. В очереди: {self.bundle}")

                    unclaimed = [i for i in range(self.num_tasks) if self.winning_agents[i] == "none"]
                    if unclaimed:
                        self.get_logger().warn(
                            f"[{self.drone_id}] ВНИМАНИЕ: {len(unclaimed)} сектор(ов) не разобрано роем "
                            f"из-за ограничения MAX_BUNDLE_JUMP: {unclaimed}"
                        )

                    self.current_state = self.STATE_EXECUTING
                    self.replan_count = 0

    def consensus_callback(self, msg):
        with self.lock:
            self.last_heartbeat[msg.bidder_id] = self.get_clock().now().nanoseconds / 1e9
            self.peer_states[msg.bidder_id] = msg.state

            if msg.bidder_id == self.drone_id or self.current_state in (self.STATE_DONE, self.STATE_EMERGENCY):
                return

            overruled = False
            data_changed = False

            for i in range(len(msg.task_ids)):
                n_bid = msg.prices[i]
                n_winner = msg.winners[i]

                if n_winner in self.dead_peers or msg.state == self.STATE_EMERGENCY:
                    continue

                if n_winner == "DONE":
                    if self.winning_agents[i] != "DONE":
                        self.my_bids[i] = 99999.0
                        self.winning_agents[i] = "DONE"
                        if i in self.bundle:
                            overruled = True
                        else:
                            data_changed = True
                    continue

                if n_winner == self.drone_id and self.winning_agents[i] != "DONE":
                    if i not in self.bundle and self.winning_agents[i] != self.drone_id:
                        if self.winning_agents[i] == "none":
                            self.my_bids[i] = 0.0
                            self.winning_agents[i] = "none"
                    continue

                if n_bid > self.my_bids[i] + 0.1:
                    if self.winning_agents[i] == self.drone_id:
                        self.get_logger().warn(f"[{self.drone_id}] 🔴 ПЕРЕБИТО! Потерял сектор {i}.")
                        overruled = True
                    else:
                        data_changed = True
                    self.my_bids[i] = n_bid
                    self.winning_agents[i] = n_winner

                elif abs(n_bid - self.my_bids[i]) <= 0.1 and n_bid > 0.0:
                    if _get_drone_idx(n_winner) < _get_drone_idx(self.winning_agents[i]):
                        if self.winning_agents[i] == self.drone_id:
                            self.get_logger().warn(f"[{self.drone_id}] 🟡 ТАЙ-БРЕЙК! Отдаю сектор {i} дрону {n_winner}.")
                            overruled = True
                        else:
                            data_changed = True
                        self.my_bids[i] = n_bid
                        self.winning_agents[i] = n_winner

                    elif self.winning_agents[i] == msg.bidder_id and n_winner != self.winning_agents[i]:
                        self.my_bids[i] = n_bid
                        self.winning_agents[i] = n_winner
                        data_changed = True

                elif self.winning_agents[i] == msg.bidder_id and n_bid < self.my_bids[i] - 0.1:
                    self.my_bids[i] = n_bid
                    self.winning_agents[i] = n_winner
                    data_changed = True

            if overruled or data_changed:
                self.stable_ticks = 0

            if overruled:
                if self.current_state in (self.STATE_READY, self.STATE_EXECUTING):
                    self.current_state = self.STATE_BIDDING

                self.bidding_start_time = None

    def get_boustrophedon_for_cell(self, task_id, start_loc):
        cell_points = self.grid_points[self.point_labels == task_id]
        if len(cell_points) == 0: return []

        min_x, max_x = np.min(cell_points[:, 0]), np.max(cell_points[:, 0])
        min_y, max_y = np.min(cell_points[:, 1]), np.max(cell_points[:, 1])
        span_x, span_y = max_x - min_x, max_y - min_y
        waypoints = []

        if span_x > span_y:
            unique_y = np.unique(cell_points[:, 1])
            if abs(start_loc[1] - max_y) < abs(start_loc[1] - min_y): unique_y = unique_y[::-1]
            direction = -1 if abs(start_loc[0] - max_x) < abs(start_loc[0] - min_x) else 1
            for y_val in unique_y:
                x_vals = np.sort(cell_points[cell_points[:, 1] == y_val][:, 0])
                if direction == -1: x_vals = x_vals[::-1]

                if len(x_vals) > 2:
                    waypoints.append([float(x_vals[0]), float(y_val), self.flight_altitude])
                    waypoints.append([float(x_vals[-1]), float(y_val), self.flight_altitude])
                else:
                    for x_val in x_vals:
                        waypoints.append([float(x_val), float(y_val), self.flight_altitude])
                direction *= -1
        else:
            unique_x = np.unique(cell_points[:, 0])
            if abs(start_loc[0] - max_x) < abs(start_loc[0] - min_x): unique_x = unique_x[::-1]
            direction = -1 if abs(start_loc[1] - max_y) < abs(start_loc[1] - min_y) else 1
            for x_val in unique_x:
                y_vals = np.sort(cell_points[cell_points[:, 0] == x_val][:, 1])
                if direction == -1: y_vals = y_vals[::-1]

                if len(y_vals) > 2:
                    waypoints.append([float(x_val), float(y_vals[0]), self.flight_altitude])
                    waypoints.append([float(x_val), float(y_vals[-1]), self.flight_altitude])
                else:
                    for y_val in y_vals:
                        waypoints.append([float(x_val), float(y_val), self.flight_altitude])
                direction *= -1
        return waypoints

    def execute_mission(self):
        takeoff_delay = self.drone_idx * 2.0
        self.get_logger().info(f"[{self.drone_id}] Жду очереди на взлет {takeoff_delay} сек...")
        self.get_clock().sleep_for(Duration(seconds=float(takeoff_delay)))

        self.get_logger().info(f"[{self.drone_id}] Запрос разрешений (Arm/Offboard/Takeoff)...")

        try:
            self.drone.arm()
            self.drone.offboard()
            self.drone.takeoff(self.flight_altitude, speed=1.0)
            takeoff_timeout = 15.0
            start_wait = self.get_clock().now().nanoseconds / 1e9

            while (self.get_clock().now().nanoseconds / 1e9) - start_wait < takeoff_timeout:
                if self.abort_mission_event.is_set():
                    return

                pos = self.drone.position
                if pos is not None and len(pos) >= 3:
                    current_z = pos[2]
                    if current_z >= self.flight_altitude * 0.8:
                        self.get_logger().info(f"[{self.drone_id}] Взлет подтвержден (Z: {current_z:.2f}м)")
                        break
                self.get_clock().sleep_for(Duration(seconds=0.5))
            else:
                raise RuntimeError("Таймаут взлета (возможно, сбой GPS или отказ PX4).")

        except Exception as e:
            self.get_logger().error(f"[{self.drone_id}] КРИТИЧЕСКИЙ СБОЙ СТАРТА: {e}. Отмена миссии!")
            with self.lock:
                self.current_state = self.STATE_EMERGENCY
                self.bundle.clear()
                for i in range(self.num_tasks):
                    if self.winning_agents[i] == self.drone_id:
                        self.my_bids[i] = 0.0
                        self.winning_agents[i] = "none"
                self.broadcast_packet()

            self.abort_mission_event.set()
            try:
                self.drone.land(speed=0.5)
            except:
                pass
            return

        self.abort_mission_event.clear()
        self.exec_start_time = self.get_clock().now().nanoseconds / 1e9

        while not self.abort_mission_event.is_set():
            target_sector = None

            with self.lock:
                if not self.bundle:
                    break

                target_sector = self.bundle[0]
                sector_owner = self.winning_agents[target_sector]

                if sector_owner == "DONE" or sector_owner != self.drone_id:
                    self.bundle.pop(0)
                    continue

                pos = self.drone.position
                if pos is not None and len(pos) >= 2:
                    current_phys_loc = [pos[0], pos[1]]
                else:
                    current_phys_loc = [self.anchor_position[0], self.anchor_position[1]]

                waypoints = self.get_boustrophedon_for_cell(target_sector, current_phys_loc)

            sector_aborted = False
            is_lost = False

            for idx, wp in enumerate(waypoints):
                try:
                    target_pos = np.array([wp[0], wp[1], self.flight_altitude])
                    is_last_wp = (idx == len(waypoints) - 1)

                    while not self.abort_mission_event.is_set():

                        if self.current_state in (self.STATE_SYNC_DEATH, self.STATE_BIDDING, self.STATE_READY):
                            curr_pos = self.drone.position
                            if curr_pos is not None and len(curr_pos) >= 3:
                                z_corr = 1.0 * (self.flight_altitude - curr_pos[2])
                                self.drone.motion_ref_handler.speed.send_speed_command_with_yaw_speed(
                                    twist=[0.0, 0.0, float(z_corr)], twist_frame_id='earth', yaw_speed=0.0
                                )
                            self.get_clock().sleep_for(Duration(seconds=0.1))

                            if self.winning_agents[target_sector] != self.drone_id:
                                is_lost = True
                            elif is_lost:
                                is_lost = False

                            continue

                        if not is_lost:
                            with self.lock:
                                if self.winning_agents[target_sector] != self.drone_id:
                                    is_lost = True
                                    self.get_logger().warn(f"[{self.drone_id}] Сектор {target_sector} перебит в фоне! Доделываю пролет и ухожу.")

                        pos = self.drone.position
                        if pos is None or len(pos) < 3:
                            self.get_clock().sleep_for(Duration(seconds=0.05))
                            continue

                        curr_pos = np.array(pos)
                        current_time = self.get_clock().now().nanoseconds / 1e9

                        with self.lock:
                            ego_vel = self.current_velocity.copy()

                        vec_to_goal = target_pos - curr_pos
                        dist_to_goal = math.hypot(vec_to_goal[0], vec_to_goal[1])

                        if dist_to_goal < 0.5:
                            if is_last_wp:
                                self.drone.motion_ref_handler.speed.send_speed_command_with_yaw_speed(
                                    twist=[0.0, 0.0, 0.0], twist_frame_id='earth', yaw_speed=0.0
                                )
                            break

                        F_att = (vec_to_goal / np.linalg.norm(vec_to_goal)) * self.K_ATT
                        F_att_gnron = np.array([0.0, 0.0, 0.0])

                        with self.lock:
                            for dead_id in self.dead_peers:
                                if dead_id in self.peers_positions:
                                    del self.peers_positions[dead_id]
                                if dead_id in self.peers_velocities:
                                    del self.peers_velocities[dead_id]
                            snapshot_peers = {p_id: p_pos.copy() for p_id, p_pos in self.peers_positions.items()}
                            snapshot_peer_vels = {p_id: p_vel.copy() for p_id, p_vel in self.peers_velocities.items()}

                        F_rep = np.array([0.0, 0.0, 0.0])

                        startup_phase = (
                            self.exec_start_time is not None and
                            (current_time - self.exec_start_time) < 4.0
                        )

                        gnron_dist = max(dist_to_goal, self.GNRON_MIN_REF)

                        for p_id, p_pos in snapshot_peers.items():
                            diff = curr_pos - p_pos
                            dist = np.linalg.norm(diff)

                            if dist < self.SAFE_DIST and dist > 0.01:
                                peer_vel = snapshot_peer_vels.get(p_id, np.zeros(3))
                                rel_vel = ego_vel - peer_vel
                                V_close = -np.dot(rel_vel, (diff / dist))

                                # ИНТЕГРИРОВАНО: Игнорируем только если дроны ФИЗИЧЕСКИ разлетаются
                                if dist > self.SAFE_DIST * 0.85 and V_close < 0.0 and not startup_phase:
                                    continue

                                base_rep = self.K_REP * (1.0/dist - 1.0/self.SAFE_DIST) * (1.0/dist**2)
                                F_rep1 = (diff / dist) * base_rep * (gnron_dist**2)

                                rep2_mag = self.K_REP * ((1.0/dist - 1.0/self.SAFE_DIST)**2) * gnron_dist
                                if dist_to_goal > 0.01:
                                    F_rep2 = (vec_to_goal / dist_to_goal) * rep2_mag
                                else:
                                    F_rep2 = np.zeros(3)

                                if V_close > 0:
                                    F_rep1 *= (1.0 + V_close * 1.5)

                                vortex = np.array([-diff[1], diff[0], 0.0])
                                vortex_norm = np.linalg.norm(vortex)
                                if vortex_norm > 0:
                                    vortex = (vortex / vortex_norm) * (np.linalg.norm(F_rep1) * 0.5)
                                else:
                                    vortex = np.zeros(3)

                                F_rep += F_rep1 + vortex
                                F_att_gnron += F_rep2

                        V_total = F_att + F_att_gnron + F_rep
                        V_total[2] = 1.0 * (self.flight_altitude - curr_pos[2])

                        v_mag = np.linalg.norm(V_total)
                        if v_mag > self.MAX_SPEED:
                            V_total = (V_total / v_mag) * self.MAX_SPEED

                        self.drone.motion_ref_handler.speed.send_speed_command_with_yaw_speed(
                            twist=[float(V_total[0]), float(V_total[1]), float(V_total[2])],
                            twist_frame_id='earth',
                            yaw_speed=0.0
                        )

                        # ПУБЛИКАЦИЯ ГИБРИДНОЙ ТЕЛЕМЕТРИИ
                        current_stamp = self.get_clock().now().to_msg()
                        
                        p_msg = PointStamped()
                        p_msg.header.stamp = current_stamp
                        p_msg.header.frame_id = self.drone_id
                        p_msg.point.x = float(curr_pos[0])
                        p_msg.point.y = float(curr_pos[1])
                        p_msg.point.z = float(curr_pos[2])
                        self.telemetry_pos_pub.publish(p_msg)

                        v_msg = TwistStamped()
                        v_msg.header.stamp = current_stamp
                        v_msg.header.frame_id = self.drone_id
                        v_msg.twist.linear.x = float(ego_vel[0])
                        v_msg.twist.linear.y = float(ego_vel[1])
                        v_msg.twist.linear.z = float(ego_vel[2])
                        self.telemetry_vel_pub.publish(v_msg)

                        self.get_clock().sleep_for(Duration(seconds=0.05))

                except Exception as e:
                    self.get_logger().error(f"[{self.drone_id}] Ошибка APF при полете: {e}. Пропускаю сектор.")
                    sector_aborted = True
                    break

                if is_lost:
                    if idx % 2 == 1 or idx == len(waypoints) - 1:
                        sector_aborted = True
                        break

            if self.abort_mission_event.is_set():
                break

            if sector_aborted:
                with self.lock:
                    if target_sector in self.bundle:
                        self.bundle.remove(target_sector)
                continue

            with self.lock:
                self.my_bids[target_sector] = 99999.0
                self.winning_agents[target_sector] = "DONE"

                if target_sector in self.bundle:
                    self.bundle.remove(target_sector)

                self.get_logger().info(f"[{self.drone_id}] СЕКТОР {target_sector} ЗАВЕРШЕН (DONE).")
                self.broadcast_packet()

        if not self.abort_mission_event.is_set() and not self.emergency_land_triggered:
            self.get_logger().info(f"[{self.drone_id}] Все задачи выполнены. Штатная посадка (Переход в STATE_DONE).")
            self.current_state = self.STATE_DONE
            self.broadcast_packet()
            try:
                self.drone.land(speed=0.5)
            except Exception as e:
                self.get_logger().error(f"[{self.drone_id}] Ошибка API при посадке: {e}")

def main(args=None):
    rclpy.init(args=args)
    drone_id = sys.argv[1] if len(sys.argv) > 1 else 'drone0'
    swarm_size = int(sys.argv[2]) if len(sys.argv) > 2 else 10

    node = DecentralizedSwarmNode(drone_id, swarm_size)

    def exit_gracefully(signum, frame):
        node.get_logger().error(f"[{node.drone_id}] МОЗГ УБИТ (Сигнал {signum})! Взведен флаг экстренной посадки.")
        node.emergency_land_triggered = True
        node.abort_mission_event.set()

        def harakiri():
            time.sleep(2.0)
            node.get_logger().info(f"[{node.drone_id}] Процесс жестко завершен. Выход.")
            os._exit(0)

        threading.Thread(target=harakiri, daemon=True).start()

    signal.signal(signal.SIGINT, exit_gracefully)
    signal.signal(signal.SIGTERM, exit_gracefully)

    try:
        rclpy.spin(node)
    except Exception as e:
        node.get_logger().error(f"Критическая ошибка Node: {e}")
    finally:
        try:
            node.drone.shutdown()
        except Exception:
            pass
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()
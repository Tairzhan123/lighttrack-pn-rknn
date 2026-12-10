#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.utilities import remove_ros_args
from as2_python_api.drone_interface import DroneInterface
from as2_python_api.modules.motion_reference_handler_module import MotionReferenceHandlerModule
from cbba_msgs.msg import CbbaPacket
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
import math
import threading
import numpy as np
from scipy.cluster.vq import kmeans, vq
import warnings
import signal
import sys
import os
import time as wallclock

warnings.filterwarnings("ignore", category=UserWarning)


def _get_drone_idx(d_id):
    if d_id.startswith('drone'):
        try:
            return int(d_id.replace('drone', ''))
        except ValueError:
            return 9999
    return 9999


class DecentralizedSwarmNode(Node):
    def __init__(self, drone_id, swarm_size):
        super().__init__(
            f'{drone_id}_cbba_logic',
            parameter_overrides=[Parameter('use_sim_time', Parameter.Type.BOOL, True)],
        )
        self.drone_id = drone_id

        self.MAX_SPEED = 16.67
        self.COMMAND_FLIGHT_SPEED = 19.17

        self.BATTERY_CAPACITY_WH = 500.0
        self.CRUISE_POWER_W = 3000.0

        self.MAX_FLIGHT_TIME_SEC = (self.BATTERY_CAPACITY_WH / self.CRUISE_POWER_W) * 3600.0
        self.MAX_MISSION_DISTANCE = self.MAX_SPEED * self.MAX_FLIGHT_TIME_SEC

        self.USABLE_BATTERY_RATIO = 1.0
        self.USABLE_BATTERY_WH = self.BATTERY_CAPACITY_WH * self.USABLE_BATTERY_RATIO
        self.USABLE_FLIGHT_TIME_SEC = (self.USABLE_BATTERY_WH / self.CRUISE_POWER_W) * 3600.0
        self.USABLE_MISSION_DISTANCE = self.MAX_SPEED * self.USABLE_FLIGHT_TIME_SEC

        self.get_logger().info(
            f"[{self.drone_id}] Теоретическая дальность: {self.MAX_MISSION_DISTANCE/1000:.1f} км "
            f"({self.MAX_FLIGHT_TIME_SEC/60:.1f} мин)"
        )

        self.CAMERA_HFOV_DEG = 80.0
        self.VIRTUAL_ALTITUDE = 100.0
        self.SIDELAP_RATIO = 0.30

        w_footprint = 2.0 * self.VIRTUAL_ALTITUDE * math.tan(math.radians(self.CAMERA_HFOV_DEG / 2.0))
        self.SWATH_WIDTH = w_footprint * (1.0 - self.SIDELAP_RATIO)
        self.COVERAGE_MARGIN = self.SWATH_WIDTH * 0.15

        self.poly_x_min = -1000.0
        self.poly_x_max = 1000.0
        self.poly_y_min = -1000.0
        self.poly_y_max = 1000.0

        width = self.poly_x_max - self.poly_x_min
        height = self.poly_y_max - self.poly_y_min
        total_area = width * height

        sector_capacity = 117000.0
        self.num_tasks = math.ceil(total_area / sector_capacity)

        avg_cell_span = math.sqrt(total_area / self.num_tasks)
        self.MAX_BUNDLE_JUMP = avg_cell_span * 3.0
        self.JUMP_PENALTY_PER_METER = 0.2

        self.get_logger().info(
            f"[{self.drone_id}] Секторов: {self.num_tasks}, "
            f"MAX_BUNDLE_JUMP={self.MAX_BUNDLE_JUMP:.1f} м, "
            f"JUMP_PENALTY={self.JUMP_PENALTY_PER_METER} балл/м"
        )

        self.STATE_WAITING = 0
        self.STATE_BIDDING = 2
        self.STATE_READY = 3
        self.STATE_EXECUTING = 4
        self.STATE_EMERGENCY = 5
        self.STATE_DONE = 6
        self.STATE_SYNC_DEATH = 7

        self.drone_idx = _get_drone_idx(self.drone_id)
        if self.drone_idx == 9999:
            self.get_logger().error("FAIL-FAST: Некорректный ID дрона.")
            sys.exit(1)

        self.flight_altitude = 1.5 + (self.drone_idx * 1.5)

        self.expected_peers = swarm_size
        self.replan_count = 0
        self.MAX_REPLANS = swarm_size + 2
        self.bidding_start_time = None
        self.bidding_timeout = 60.0

        # ИСПРАВЛЕНИЕ QoS: BEST_EFFORT предотвратит коллапс сети и буферизацию
        auction_qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        self.drone = DroneInterface(drone_id, use_sim_time=True, verbose=False)
        self.drone.motion_ref_handler = MotionReferenceHandlerModule(self.drone)
        self.consensus_pub = self.create_publisher(CbbaPacket, '/swarm/consensus', auction_qos_profile)
        self.consensus_sub = self.create_subscription(CbbaPacket, '/swarm/consensus', self.consensus_callback, auction_qos_profile)

        self.current_state = self.STATE_WAITING
        self.peer_states = {self.drone_id: self.current_state}

        now_sec = self.get_clock().now().nanoseconds / 1e9
        self.boot_time = now_sec if now_sec > 0.0 else None

        # Маркеры сессии и хронологии на основе реального времени (уникальны при рестарте даже до /clock)
        self.boot_time_ns = wallclock.time_ns()
        self.seq_num = 0
        self.peer_seq_markers = {}
        self.sync_death_start_time = None
        self.sync_death_timeout = 5.0

        self.last_heartbeat = {}
        self.dead_peers = set()

        self.mission_thread = None
        self.abort_mission_event = threading.Event()
        self.emergency_land_triggered = False
        self.already_landing = False

        self.watchdog_timer = self.create_timer(1.0, self.watchdog_loop)

        self.bundle = []
        self.anchor_position = None
        self.lock = threading.RLock()

        self.last_speed_sample_time = None
        self.last_rtf_warn_wall = 0.0

        self.generate_voronoi_cells()
        self.task_ids = list(range(self.num_tasks))
        self.my_bids = [0.0] * self.num_tasks
        self.winning_agents = ["none"] * self.num_tasks
        self.task_timestamps = [0] * self.num_tasks
        self.stable_ticks = 0
        self.wait_ticks = 0
        self.timer = self.create_timer(0.5, self.main_loop)

    def interruptible_sleep(self, duration_sec, poll_interval=0.05):
        start_sim = self.get_clock().now().nanoseconds / 1e9
        start_wall = wallclock.time()
        target_sim = start_sim + duration_sec

        while not self.abort_mission_event.is_set():
            now_sim = self.get_clock().now().nanoseconds / 1e9
            if now_sim >= target_sim:
                elapsed_sim = now_sim - start_sim
                elapsed_wall = wallclock.time() - start_wall
                if elapsed_wall > 0.001:
                    local_rtf = elapsed_sim / elapsed_wall
                    if local_rtf < 0.5:
                        now_wall = wallclock.time()
                        if now_wall - self.last_rtf_warn_wall >= 10.0:
                            self.last_rtf_warn_wall = now_wall
                            self.get_logger().warn(
                                f"[{self.drone_id}] ТОРМОЖЕНИЕ ПОТОКА! Локальный RTF: {local_rtf:.2f}"
                            )
                return
            self.abort_mission_event.wait(max(0.005, min(poll_interval, target_sim - now_sim)))

    def log_speed_sample(self, commanded_speed):
        current_velocity = self.drone.speed
        if current_velocity is None or len(current_velocity) < 2:
            return
        now = self.get_clock().now().nanoseconds / 1e9
        if self.last_speed_sample_time is None:
            self.last_speed_sample_time = now
            return
        dt = now - self.last_speed_sample_time
        if dt >= 5.0:
            actual_speed = math.hypot(current_velocity[0], current_velocity[1])
            self.get_logger().info(
                f"[{self.drone_id}] Скорость: команда={commanded_speed:.2f} м/с, "
                f"телеметрия={actual_speed:.2f} м/с"
            )
            self.last_speed_sample_time = now

    def generate_voronoi_cells(self):
        step = self.SWATH_WIDTH
        grid_x, grid_y = np.mgrid[self.poly_x_min:self.poly_x_max:step, self.poly_y_min:self.poly_y_max:step]
        self.grid_points = np.vstack((grid_x.flatten(), grid_y.flatten())).T

        if len(self.grid_points) < self.num_tasks * 3:
            self.get_logger().error(
                f"[{self.drone_id}] Сетка слишком грубая для {self.num_tasks} секторов "
                f"({len(self.grid_points)} точек)."
            )
            sys.exit(1)

        np.random.seed(42)
        self.task_locations, _ = kmeans(self.grid_points, self.num_tasks)
        if len(self.task_locations) < self.num_tasks:
            self.get_logger().warn(
                f"[{self.drone_id}] k-means вернул {len(self.task_locations)} кластеров вместо {self.num_tasks}. Корректирую num_tasks."
            )
            self.num_tasks = len(self.task_locations)
        self.point_labels, _ = vq(self.grid_points, self.task_locations)

        unique, counts = np.unique(self.point_labels, return_counts=True)
        empty_clusters = set(range(self.num_tasks)) - set(unique.tolist())
        if empty_clusters:
            self.get_logger().warn(
                f"[{self.drone_id}] ВНИМАНИЕ: пустые кластеры после k-means: {sorted(empty_clusters)}."
            )

    def _release_my_tasks(self):
        self.bundle.clear()
        for i in range(self.num_tasks):
            if self.winning_agents[i] == self.drone_id:
                self.my_bids[i] = 0.0
                self.winning_agents[i] = "none"
                self.task_timestamps[i] = 0

    def watchdog_loop(self):
        with self.lock:
            if self.current_state in (self.STATE_WAITING, self.STATE_DONE, self.STATE_EMERGENCY):
                return
            current_time = self.get_clock().now().nanoseconds / 1e9
            if current_time <= 0.0:
                return
            if self.boot_time is None:
                self.boot_time = current_time

            startup_grace = (current_time - self.boot_time < 10.0)

            for peer_id in list(self.peer_states.keys()):
                if peer_id == self.drone_id or peer_id in self.dead_peers:
                    continue
                last_seen = self.last_heartbeat.get(peer_id, self.boot_time)
                peer_state = self.peer_states.get(peer_id, self.STATE_WAITING)

                is_timeout = (not startup_grace) and (current_time - last_seen > 20.0)
                is_emergency = (peer_state == self.STATE_EMERGENCY)

                if is_timeout or is_emergency:
                    reason = "ТАЙМАУТ СЕТИ" if is_timeout else "EMERGENCY СТАТУС"
                    self.get_logger().error(f"[{self.drone_id}] WATCHDOG: {peer_id} выбыл ({reason}).")
                    self.dead_peers.add(peer_id)
                    self.handle_peer_death(peer_id)

    def handle_peer_death(self, dead_id):
        with self.lock:
            self.replan_count += 1

            if self.replan_count > self.MAX_REPLANS:
                self.get_logger().error(f"[{self.drone_id}] Превышен лимит перепланировок. Экстренная посадка.")
                self.current_state = self.STATE_EMERGENCY
                self._release_my_tasks()
                self.abort_mission_event.set()
                self.emergency_land_triggered = True
                self.broadcast_packet()
                return

            active_peers_list = [p for p in list(self.peer_states.keys()) if p not in self.dead_peers and p != self.drone_id]
            self.expected_peers = len(active_peers_list) + 1

            self.get_logger().warn(f"[{self.drone_id}] Переход в STATE_SYNC_DEATH из-за {dead_id}.")
            self.current_state = self.STATE_SYNC_DEATH
            self.sync_death_start_time = self.get_clock().now().nanoseconds / 1e9
            self.stable_ticks = 0
            self.bidding_start_time = None

            curr_pos = self.drone.position
            if curr_pos is not None and len(curr_pos) >= 2 and not np.isnan(curr_pos).any():
                self.anchor_position = [float(curr_pos[0]), float(curr_pos[1])]

            for i in range(self.num_tasks):
                if self.winning_agents[i] == dead_id:
                    self.my_bids[i] = 0.0
                    self.winning_agents[i] = "none"
                    self.task_timestamps[i] = 0

            self.broadcast_packet()

    def get_boustrophedon_for_cell(self, task_id, start_loc):
        cell_points = self.grid_points[self.point_labels == task_id]
        if len(cell_points) == 0:
            return []

        cell_points = np.round(cell_points, 1)

        min_x, max_x = np.min(cell_points[:, 0]), np.max(cell_points[:, 0])
        min_y, max_y = np.min(cell_points[:, 1]), np.max(cell_points[:, 1])

        var_x = np.var(cell_points[:, 0])
        var_y = np.var(cell_points[:, 1])

        waypoints = []

        if var_x > var_y:
            unique_y = np.unique(cell_points[:, 1])
            if abs(start_loc[1] - max_y) < abs(start_loc[1] - min_y):
                unique_y = unique_y[::-1]

            direction = -1 if abs(start_loc[0] - max_x) < abs(start_loc[0] - min_x) else 1

            for y_val in unique_y:
                row_x_vals = cell_points[np.isclose(cell_points[:, 1], y_val, atol=0.2)][:, 0]
                if len(row_x_vals) == 0:
                    continue
                x_start = max(self.poly_x_min, float(np.min(row_x_vals)) - self.COVERAGE_MARGIN)
                x_end = min(self.poly_x_max, float(np.max(row_x_vals)) + self.COVERAGE_MARGIN)

                if direction == -1:
                    waypoints.append([x_end, float(y_val), self.flight_altitude])
                    waypoints.append([x_start, float(y_val), self.flight_altitude])
                else:
                    waypoints.append([x_start, float(y_val), self.flight_altitude])
                    waypoints.append([x_end, float(y_val), self.flight_altitude])
                direction *= -1
        else:
            unique_x = np.unique(cell_points[:, 0])
            if abs(start_loc[0] - max_x) < abs(start_loc[0] - min_x):
                unique_x = unique_x[::-1]

            direction = -1 if abs(start_loc[1] - max_y) < abs(start_loc[1] - min_y) else 1

            for x_val in unique_x:
                col_y_vals = cell_points[np.isclose(cell_points[:, 0], x_val, atol=0.2)][:, 1]
                if len(col_y_vals) == 0:
                    continue
                y_start = max(self.poly_y_min, float(np.min(col_y_vals)) - self.COVERAGE_MARGIN)
                y_end = min(self.poly_y_max, float(np.max(col_y_vals)) + self.COVERAGE_MARGIN)

                if direction == -1:
                    waypoints.append([float(x_val), y_end, self.flight_altitude])
                    waypoints.append([float(x_val), y_start, self.flight_altitude])
                else:
                    waypoints.append([float(x_val), y_start, self.flight_altitude])
                    waypoints.append([float(x_val), y_end, self.flight_altitude])
                direction *= -1

        return waypoints

    def estimate_flight_time_for_segment(self, dist):
        if dist < 0.1:
            return 0.0

        MAX_ACCEL = 3.0
        MAX_DECEL = 5.0
        V_MAX = self.MAX_SPEED
        TURN_PENALTY_SEC = 1.5

        d_acc = (V_MAX ** 2) / (2.0 * MAX_ACCEL)
        d_dec = (V_MAX ** 2) / (2.0 * MAX_DECEL)

        if dist >= (d_acc + d_dec):
            t_acc = V_MAX / MAX_ACCEL
            t_dec = V_MAX / MAX_DECEL
            d_cruise = dist - d_acc - d_dec
            t_cruise = d_cruise / V_MAX
            return t_acc + t_cruise + t_dec + TURN_PENALTY_SEC
        else:
            v_peak = math.sqrt(dist / (1.0 / (2.0 * MAX_ACCEL) + 1.0 / (2.0 * MAX_DECEL)))
            t_acc = v_peak / MAX_ACCEL
            t_dec = v_peak / MAX_DECEL
            return t_acc + t_dec + TURN_PENALTY_SEC

    def calculate_task_distance_and_energy(self, task_id, start_loc):
        waypoints = self.get_boustrophedon_for_cell(task_id, start_loc)
        if not waypoints:
            return 0.0, 0.0, 0.0

        total_distance = 0.0
        total_time_sec = 0.0
        current_loc = start_loc

        for i, wp in enumerate(waypoints):
            dist = math.hypot(wp[0] - current_loc[0], wp[1] - current_loc[1])
            total_distance += dist
            total_time_sec += self.estimate_flight_time_for_segment(dist)

            if i < len(waypoints) - 1:
                total_time_sec += 2.0

            current_loc = wp

        cost_wh = self.CRUISE_POWER_W * (total_time_sec / 3600.0)
        return total_distance, cost_wh, total_time_sec

    def calculate_improved_score(self, cost_wh, bundle_len):
        base_score = max(0.0, self.BATTERY_CAPACITY_WH - cost_wh)
        workload_factor = 0.95 ** bundle_len
        return base_score * workload_factor

    def is_sector_reachable(self, task_id):
        cell_points = self.grid_points[self.point_labels == task_id]
        return len(cell_points) >= 3

    def build_bundle(self):
        curr_pos = self.drone.position
        if curr_pos is not None and len(curr_pos) >= 2 and not np.isnan(curr_pos).any():
            current_phys_loc = [float(curr_pos[0]), float(curr_pos[1])]
        elif self.anchor_position is not None:
            current_phys_loc = [self.anchor_position[0], self.anchor_position[1]]
        else:
            return False

        bundle_changed = False

        cut_idx = -1
        for idx_b, t in enumerate(self.bundle):
            if self.winning_agents[t] != self.drone_id:
                cut_idx = idx_b
                break

        if cut_idx != -1:
            dropped_tasks = self.bundle[cut_idx:]
            self.bundle = self.bundle[:cut_idx]
            for t in dropped_tasks:
                if self.winning_agents[t] == self.drone_id:
                    self.my_bids[t] = 0.0
                    self.winning_agents[t] = "none"
                    self.task_timestamps[t] = 0
            bundle_changed = True

        for i in range(self.num_tasks):
            if self.winning_agents[i] == self.drone_id and i not in self.bundle:
                self.winning_agents[i] = "none"
                self.my_bids[i] = 0.0
                self.task_timestamps[i] = 0
                bundle_changed = True

        tail_loc = [current_phys_loc[0], current_phys_loc[1]]
        current_distance = 0.0
        current_energy = 0.0
        for t in self.bundle:
            d, e, _ = self.calculate_task_distance_and_energy(t, tail_loc)
            current_distance += d
            current_energy += e
            waypoints = self.get_boustrophedon_for_cell(t, tail_loc)
            if waypoints:
                tail_loc = [waypoints[-1][0], waypoints[-1][1]]
            else:
                tail_loc = list(self.task_locations[t])

        while True:
            is_starving = len(self.bundle) == 0
            margin_dist = 1.0 if is_starving else 0.95
            max_energy_local = self.BATTERY_CAPACITY_WH * (0.98 if is_starving else 0.95)

            best_task = -1
            best_score = -float('inf')
            best_task_dist = 0.0
            best_task_energy = 0.0
            best_tail = None
            best_jump_dist = 0.0

            for j in self.task_ids:
                if self.winning_agents[j] == self.drone_id or self.winning_agents[j] == "DONE":
                    continue

                if not self.is_sector_reachable(j):
                    continue

                candidate_wps = self.get_boustrophedon_for_cell(j, tail_loc)
                if not candidate_wps:
                    continue
                first_wp = candidate_wps[0]
                dist_to_candidate = math.hypot(
                    first_wp[0] - tail_loc[0],
                    first_wp[1] - tail_loc[1]
                )

                if self.bundle and dist_to_candidate > self.MAX_BUNDLE_JUMP:
                    continue

                task_dist, task_energy, _ = self.calculate_task_distance_and_energy(j, tail_loc)

                test_distance = current_distance + task_dist
                test_energy = current_energy + task_energy

                if test_distance > self.MAX_MISSION_DISTANCE * margin_dist:
                    continue
                if test_energy > max_energy_local:
                    continue

                score = self.calculate_improved_score(test_energy, len(self.bundle))
                score -= dist_to_candidate * self.JUMP_PENALTY_PER_METER
                margin_bid = 1.0

                if len(self.bundle) > 0:
                    prev_task = self.bundle[-1]
                    prev_score = self.my_bids[prev_task]
                    if score >= prev_score:
                        score = prev_score - 0.1

                if score > self.my_bids[j] + margin_bid and score > best_score:
                    best_score = score
                    best_task = j
                    best_task_dist = task_dist
                    best_task_energy = task_energy
                    best_jump_dist = dist_to_candidate

                    if candidate_wps:
                        best_tail = [candidate_wps[-1][0], candidate_wps[-1][1]]
                    else:
                        best_tail = list(self.task_locations[j])

            if best_task == -1:
                break

            self.bundle.append(best_task)
            self.my_bids[best_task] = best_score
            self.winning_agents[best_task] = self.drone_id

            current_distance += best_task_dist
            current_energy += best_task_energy
            tail_loc = best_tail
            bundle_changed = True

            self.get_logger().info(
                f"[{self.drone_id}] СТАВКА: Сектор {best_task}. Score: {best_score:.1f}, "
                f"перелёт={best_jump_dist:.0f}м, энергия={current_energy:.1f}/{max_energy_local:.1f}Wh"
            )

        if not self.bundle:
            best = -1
            best_d = float('inf')
            best_fallback_score = 0.0
            for j in self.task_ids:
                if self.winning_agents[j] == "none" and self.is_sector_reachable(j):
                    task_dist, task_energy, _ = self.calculate_task_distance_and_energy(j, current_phys_loc)
                    if task_dist > self.MAX_MISSION_DISTANCE or task_energy > self.BATTERY_CAPACITY_WH * 0.98:
                        continue
                    d = math.hypot(
                        self.task_locations[j][0] - current_phys_loc[0],
                        self.task_locations[j][1] - current_phys_loc[1]
                    )
                    if d < best_d:
                        best_d = d
                        best = j
                        raw_score = self.calculate_improved_score(task_energy, 0) - d * self.JUMP_PENALTY_PER_METER
                        best_fallback_score = max(0.5, raw_score if raw_score > 0.0 else (10.0 - d / 1000.0))
            if best != -1:
                self.bundle.append(best)
                self.my_bids[best] = float(best_fallback_score)
                self.winning_agents[best] = self.drone_id
                bundle_changed = True
                self.get_logger().warn(
                    f"[{self.drone_id}] ДОБОР: взял сектор {best} (dist={best_d:.0f}м, score={best_fallback_score:.1f})."
                )

        return bundle_changed

    def broadcast_packet(self):
        self.seq_num += 1
        self.peer_states[self.drone_id] = self.current_state
        for i in range(self.num_tasks):
            if self.winning_agents[i] == self.drone_id:
                self.task_timestamps[i] = self.seq_num

        msg = CbbaPacket()
        msg.bidder_id = self.drone_id

        try:
            msg.boot_time_ns = int(self.boot_time_ns)
            msg.seq_num = int(self.seq_num)
        except AttributeError:
            pass

        msg.task_ids = [int(t) for t in self.task_ids]
        msg.prices = [float(b) for b in self.my_bids]
        msg.winners = list(self.winning_agents)
        msg.timestamps = [int(ts) for ts in self.task_timestamps]
        msg.state = int(self.current_state)
        msg.proposed_tasks = int(self.num_tasks)
        self.consensus_pub.publish(msg)

    def _land_in_background(self):
        try:
            self.drone.land(speed=0.5)
        except Exception as e:
            self.get_logger().error(f"[{self.drone_id}] Ошибка при экстренной посадке: {e}")

    def main_loop(self):
        now_sec = self.get_clock().now().nanoseconds / 1e9
        if self.boot_time is None and now_sec > 0.0:
            self.boot_time = now_sec

        if self.emergency_land_triggered:
            with self.lock:
                self.current_state = self.STATE_EMERGENCY
                self._release_my_tasks()
                self.abort_mission_event.set()
                if not self.already_landing:
                    self.get_logger().error(f"[{self.drone_id}] ВЫПОЛНЯЮ ЭКСТРЕННУЮ ПОСАДКУ.")
                    self.already_landing = True
                    # Серия из 3 пакетов STATE_EMERGENCY для надежной доставки по BEST_EFFORT UDP
                    for _ in range(3):
                        self.broadcast_packet()
                        wallclock.sleep(0.05)
                    threading.Thread(target=self._land_in_background, daemon=True).start()
                else:
                    self.broadcast_packet()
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
                            self.mission_thread = threading.Thread(
                                target=self.execute_mission, daemon=True
                            )
                            self.mission_thread.start()
                        else:
                            self.get_logger().info(f"[{self.drone_id}] Нет выигранных задач. Остаюсь на базе.")
                            self.current_state = self.STATE_DONE
                            self.broadcast_packet()
                    elif not self.mission_thread.is_alive() and self.current_state == self.STATE_EXECUTING:
                        self.get_logger().error(f"[{self.drone_id}] Рабочий поток завершился! ПЕРЕХОД В EMERGENCY.")
                        self.current_state = self.STATE_EMERGENCY
                        self._release_my_tasks()
                        self.emergency_land_triggered = True
                        self.broadcast_packet()
                return

            if self.current_state == self.STATE_WAITING:
                if self.anchor_position is None:
                    pos = self.drone.position
                    if (
                        pos is not None
                        and len(pos) >= 3
                        and not np.isnan(pos).any()
                        and (pos[0] != 0.0 or pos[1] != 0.0 or pos[2] != 0.0)
                    ):
                        self.anchor_position = [float(pos[0]), float(pos[1])]
                        self.get_logger().info(f"[{self.drone_id}] Локализация: X:{pos[0]:.2f}, Y:{pos[1]:.2f}")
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
                    if state not in (self.STATE_SYNC_DEATH, self.STATE_BIDDING, self.STATE_READY,
                                     self.STATE_DONE, self.STATE_EMERGENCY):
                        all_know_death = False
                        break

                now_sync = self.get_clock().now().nanoseconds / 1e9
                if self.sync_death_start_time is None:
                    self.sync_death_start_time = now_sync
                sync_timed_out = (now_sync - self.sync_death_start_time) >= self.sync_death_timeout

                if all_know_death or sync_timed_out:
                    if sync_timed_out and not all_know_death:
                        self.get_logger().warn(f"[{self.drone_id}] Таймаут STATE_SYNC_DEATH. Старт аукциона.")
                    else:
                        self.get_logger().info(f"[{self.drone_id}] РОЙ СИНХРОНИЗИРОВАН. СТАРТ АУКЦИОНА!")
                    self.current_state = self.STATE_BIDDING
                    self.sync_death_start_time = None
                    self.bidding_start_time = None
                    self.stable_ticks = 0
                    self.broadcast_packet()
                return

            if self.current_state == self.STATE_BIDDING:
                if self.bidding_start_time is None:
                    self.bidding_start_time = self.get_clock().now().nanoseconds / 1e9
                    self.stable_ticks = 0

                current_time = self.get_clock().now().nanoseconds / 1e9

                if current_time - self.bidding_start_time > self.bidding_timeout:
                    self.get_logger().warn(f"[{self.drone_id}] ТАЙМАУТ ТОРГОВ ({self.bidding_timeout}с)! Фиксирую план.")

                    lost_sectors = []
                    for t_id in range(self.num_tasks):
                        if self.winning_agents[t_id] == self.drone_id:
                            if t_id not in self.bundle:
                                self.winning_agents[t_id] = "none"
                                self.my_bids[t_id] = 0.0
                                lost_sectors.append(t_id)

                    if lost_sectors:
                        self.get_logger().error(
                            f"[ВАЛИДАТОР] Транзакционная дыра: сектора {lost_sectors} числились за "
                            f"{self.drone_id}, но не влезли в маршрут."
                        )

                    active_count = sum(1 for p in self.peer_states if p != self.drone_id and p not in self.dead_peers)
                    self.expected_peers = max(1, active_count + 1)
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
                    self.get_logger().info(f"[{self.drone_id}] Локальный консенсус стабилен. Подготовка к старту.")
                    self.current_state = self.STATE_READY
                    self.bidding_start_time = None

                self.broadcast_packet()
                return

            if self.current_state == self.STATE_READY:
                self.broadcast_packet()

                all_ready = True
                for peer_id, state in self.peer_states.items():
                    if peer_id == self.drone_id or peer_id in self.dead_peers:
                        continue
                    if state not in (self.STATE_READY, self.STATE_EXECUTING, self.STATE_DONE):
                        all_ready = False
                        break

                active_peers_count = sum(1 for p in self.peer_states if p != self.drone_id and p not in self.dead_peers) + 1

                if all_ready and active_peers_count >= self.expected_peers:
                    self.get_logger().info(f"[{self.drone_id}] КОНСЕНСУС ДОСТИГНУТ! ПРОДОЛЖЕНИЕ ПОЛЕТА!")

                    if self.bundle:
                        self.get_logger().info(f"[{self.drone_id}] УТВЕРЖДЕННЫЙ МАРШРУТ (СЕКТОРА): {self.bundle}")
                    else:
                        self.get_logger().warn(f"[{self.drone_id}] ВНИМАНИЕ: Узел остался без задач после торгов.")

                    unclaimed = [i for i in range(self.num_tasks) if self.winning_agents[i] == "none"]
                    if unclaimed:
                        self.get_logger().warn(f"[{self.drone_id}] UNCLAIMED: {unclaimed}")

                    self.current_state = self.STATE_EXECUTING
                    self.replan_count = 0

    def consensus_callback(self, msg):
        with self.lock:
            if hasattr(msg, 'boot_time_ns') and hasattr(msg, 'seq_num'):
                peer_boot = msg.boot_time_ns
                peer_seq = msg.seq_num
                last_boot, last_seq = self.peer_seq_markers.get(msg.bidder_id, (-1, -1))

                if peer_boot < last_boot:
                    return
                if peer_boot == last_boot and peer_seq <= last_seq:
                    return

                self.peer_seq_markers[msg.bidder_id] = (peer_boot, peer_seq)

            self.last_heartbeat[msg.bidder_id] = self.get_clock().now().nanoseconds / 1e9
            self.peer_states[msg.bidder_id] = msg.state

            if msg.bidder_id == self.drone_id or self.current_state in (self.STATE_DONE, self.STATE_EMERGENCY):
                return

            if msg.state == self.STATE_EMERGENCY:
                return

            n_entries = min(len(msg.task_ids), len(msg.prices), len(msg.winners))
            msg_timestamps = msg.timestamps if hasattr(msg, 'timestamps') else []
            overruled = False
            data_changed = False
            eps = 1e-3

            for idx_m in range(n_entries):
                i = int(msg.task_ids[idx_m])
                if i < 0 or i >= self.num_tasks:
                    continue

                n_bid = float(msg.prices[idx_m])
                n_winner = msg.winners[idx_m]
                n_ts = int(msg_timestamps[idx_m]) if idx_m < len(msg_timestamps) else 0

                # Никогда не перезаписываем уже завершенный сектор
                if self.winning_agents[i] == "DONE":
                    continue

                # Игнорируем устаревшие заявки мертвых узлов (не затираем живых победителей!)
                if n_winner in self.dead_peers:
                    if self.winning_agents[i] in self.dead_peers:
                        self.winning_agents[i] = "none"
                        self.my_bids[i] = 0.0
                        self.task_timestamps[i] = 0
                        data_changed = True
                    continue

                if n_winner == "DONE":
                    self.my_bids[i] = 99999.0
                    self.winning_agents[i] = "DONE"
                    self.task_timestamps[i] = n_ts
                    if i in self.bundle:
                        overruled = True
                    else:
                        data_changed = True
                    continue

                # Защита от «зомби-самоназначения»: чужой узел не может навязать нам задачу,
                # от которой мы уже отказались.
                if n_winner == self.drone_id and i not in self.bundle:
                    continue

                # Защита от устаревших пересказов (stale third-party gossip):
                # если мы уже получали от n_winner более свежий пакет (seq > n_ts),
                # то чужой пересказ его старой заявки устарел.
                if n_winner not in ("none", self.drone_id) and n_ts > 0:
                    _, owner_last_seq = self.peer_seq_markers.get(n_winner, (-1, -1))
                    if n_ts < owner_last_seq:
                        continue

                # Правило 3 (приоритетное): владелец сам отказался от задачи или снизил ставку
                if self.winning_agents[i] == msg.bidder_id and (
                    n_winner != msg.bidder_id or n_bid < self.my_bids[i] - eps
                ):
                    self.my_bids[i] = n_bid
                    self.winning_agents[i] = n_winner
                    self.task_timestamps[i] = n_ts if n_winner != "none" else 0
                    data_changed = True
                    continue

                if n_bid > self.my_bids[i] + eps:
                    if self.winning_agents[i] == self.drone_id:
                        overruled = True
                    else:
                        data_changed = True
                    self.my_bids[i] = n_bid
                    self.winning_agents[i] = n_winner
                    self.task_timestamps[i] = n_ts
                    continue

                if abs(n_bid - self.my_bids[i]) <= eps and n_bid > 0.0:
                    if _get_drone_idx(n_winner) < _get_drone_idx(self.winning_agents[i]):
                        if self.winning_agents[i] == self.drone_id:
                            overruled = True
                        else:
                            data_changed = True
                        self.my_bids[i] = n_bid
                        self.winning_agents[i] = n_winner
                        self.task_timestamps[i] = n_ts
                    continue

            if overruled or data_changed:
                self.stable_ticks = 0

            if overruled:
                if self.current_state in (self.STATE_READY, self.STATE_EXECUTING):
                    self.current_state = self.STATE_BIDDING
                self.bidding_start_time = None

    def execute_mission(self):
        takeoff_delay = self.drone_idx * 2.0
        self.get_logger().info(f"[{self.drone_id}] Жду очереди на взлет {takeoff_delay} сек...")
        self.interruptible_sleep(float(takeoff_delay))

        self.get_logger().info(f"[{self.drone_id}] Запрос разрешений (Arm/Offboard)...")

        armed = False
        for attempt in range(10):
            if self.abort_mission_event.is_set():
                return
            try:
                self.drone.arm()
                self.drone.offboard()
                armed = True
                break
            except Exception as e:
                self.get_logger().warn(f"[{self.drone_id}] Попытка Arm/Offboard {attempt+1} не удалась: {e}")
                self.interruptible_sleep(2.0)

        if not armed:
            self.get_logger().error(f"[{self.drone_id}] отказано в Arming. Отмена.")
            with self.lock:
                self.current_state = self.STATE_EMERGENCY
                self.bundle.clear()
                for i in range(self.num_tasks):
                    if self.winning_agents[i] == self.drone_id:
                        self.my_bids[i] = 0.0
                        self.winning_agents[i] = "none"
                self.broadcast_packet()
            self.abort_mission_event.set()
            return

        try:
            self.drone.takeoff(self.flight_altitude, speed=1.0)
            takeoff_timeout = 15.0
            start_wait = self.get_clock().now().nanoseconds / 1e9

            while (self.get_clock().now().nanoseconds / 1e9) - start_wait < takeoff_timeout:
                if self.abort_mission_event.is_set():
                    return
                pos = self.drone.position
                if pos is not None and len(pos) >= 3:
                    if pos[2] >= self.flight_altitude * 0.8:
                        self.get_logger().info(f"[{self.drone_id}] Взлет подтвержден (Z: {pos[2]:.2f}м)")
                        break
                self.interruptible_sleep(0.5)
            else:
                raise RuntimeError("Таймаут взлета.")
        except Exception as e:
            self.get_logger().error(f"[{self.drone_id}] СБОЙ ВЗЛЕТА: {e}.")
            with self.lock:
                self.current_state = self.STATE_EMERGENCY
                self.bundle.clear()
                for i in range(self.num_tasks):
                    if self.winning_agents[i] == self.drone_id:
                        self.my_bids[i] = 0.0
                        self.winning_agents[i] = "none"
                self.broadcast_packet()
            self.abort_mission_event.set()
            return

        if self.abort_mission_event.is_set():
            return

        while not self.abort_mission_event.is_set():
            target_sector = None

            with self.lock:
                if self.current_state in (self.STATE_SYNC_DEATH, self.STATE_BIDDING, self.STATE_READY):
                    wait_for_replan = True
                else:
                    wait_for_replan = False

                if not wait_for_replan:
                    if not self.bundle:
                        break

                    target_sector = self.bundle[0]
                    sector_owner = self.winning_agents[target_sector]

                    if sector_owner == "DONE" or sector_owner != self.drone_id:
                        self.bundle.pop(0)
                        continue

                    pos = self.drone.position
                    if pos is not None and len(pos) >= 2 and not np.isnan(pos).any():
                        current_phys_loc = [float(pos[0]), float(pos[1])]
                    elif self.anchor_position is not None:
                        current_phys_loc = [self.anchor_position[0], self.anchor_position[1]]
                    else:
                        self.interruptible_sleep(0.1)
                        continue

                    waypoints = self.get_boustrophedon_for_cell(target_sector, current_phys_loc)

            if wait_for_replan:
                curr_pos = self.drone.position
                if curr_pos is not None and len(curr_pos) >= 3 and not np.isnan(curr_pos).any():
                    z_corr = np.clip((self.flight_altitude - curr_pos[2]) * 1.0, -3.0, 3.0)
                    self.drone.motion_ref_handler.speed.send_speed_command_with_yaw_speed(
                        twist=[0.0, 0.0, float(z_corr)], twist_frame_id='earth', yaw_speed=0.0
                    )
                self.interruptible_sleep(0.1)
                continue

            if not waypoints:
                self.get_logger().error(
                    f"[{self.drone_id}] Сектор {target_sector}: пустой маршрут! Возвращаю в пул нераспределённых."
                )
                with self.lock:
                    self.my_bids[target_sector] = 0.0
                    self.winning_agents[target_sector] = "none"
                    if target_sector in self.bundle:
                        self.bundle.remove(target_sector)
                    self.broadcast_packet()
                continue

            sector_aborted = False
            is_lost = False
            missed_waypoints_count = 0
            critical_drone_failure = False

            current_ramped_speed = 0.0
            MAX_ACCEL = 3.0
            MAX_DECELERATION = 5.0
            LOOP_DT = 0.05

            for idx, wp in enumerate(waypoints):
                if self.abort_mission_event.is_set():
                    break

                wp_physically_captured = False

                try:
                    target_pos = np.array([wp[0], wp[1], self.flight_altitude])
                    is_last_wp = (idx == len(waypoints) - 1)

                    wp_start_time = self.get_clock().now().nanoseconds / 1e9
                    best_dist_to_goal = float('inf')
                    stagnation_ticks = 0

                    paused_duration = 0.0
                    pause_start = None

                    pos_init = self.drone.position
                    if pos_init is not None and len(pos_init) >= 2:
                        init_dist = math.hypot(target_pos[0] - pos_init[0], target_pos[1] - pos_init[1])
                    else:
                        init_dist = 4000.0

                    dynamic_timeout = max(40.0, (init_dist / 8.0) * 2.0)

                    self.last_check_time = wp_start_time
                    self.dist_at_last_check = init_dist

                    while not self.abort_mission_event.is_set():
                        current_time = self.get_clock().now().nanoseconds / 1e9

                        if self.current_state in (self.STATE_SYNC_DEATH, self.STATE_BIDDING, self.STATE_READY):
                            if pause_start is None:
                                pause_start = current_time

                            curr_pos = self.drone.position
                            if curr_pos is not None and len(curr_pos) >= 3:
                                MAX_VZ_HOVER = 3.0
                                K_P_Z_HOVER = 1.0
                                z_corr = np.clip((self.flight_altitude - curr_pos[2]) * K_P_Z_HOVER, -MAX_VZ_HOVER, MAX_VZ_HOVER)
                                self.drone.motion_ref_handler.speed.send_speed_command_with_yaw_speed(
                                    twist=[0.0, 0.0, float(z_corr)], twist_frame_id='earth', yaw_speed=0.0
                                )
                            self.log_speed_sample(0.0)
                            self.interruptible_sleep(0.1)

                            with self.lock:
                                if self.winning_agents[target_sector] != self.drone_id:
                                    is_lost = True
                                elif is_lost:
                                    is_lost = False
                            continue

                        if pause_start is not None:
                            paused_duration += current_time - pause_start
                            pause_start = None
                            best_dist_to_goal = float('inf')
                            self.last_check_time = current_time
                            pos_resume = self.drone.position
                            if pos_resume is not None and len(pos_resume) >= 2 and not np.isnan(pos_resume).any():
                                self.dist_at_last_check = math.hypot(
                                    target_pos[0] - pos_resume[0], target_pos[1] - pos_resume[1]
                                )

                        if not is_lost:
                            with self.lock:
                                if self.winning_agents[target_sector] != self.drone_id:
                                    is_lost = True
                                    self.get_logger().warn(f"[{self.drone_id}] Сектор {target_sector} перебит! Доделываю пролет и ухожу.")

                        pos = self.drone.position
                        if pos is None or len(pos) < 3:
                            if pause_start is None:
                                pause_start = current_time
                            self.interruptible_sleep(0.05)
                            continue

                        curr_pos = np.array(pos)
                        vec_to_goal = target_pos - curr_pos
                        dist_xy = math.hypot(vec_to_goal[0], vec_to_goal[1])

                        safe_approach_speed = math.sqrt(2.0 * MAX_DECELERATION * max(0.1, dist_xy))
                        target_speed = min(self.COMMAND_FLIGHT_SPEED, safe_approach_speed)
                        target_speed = max(1.5, target_speed)

                        if current_ramped_speed < target_speed:
                            current_ramped_speed = min(target_speed, current_ramped_speed + (MAX_ACCEL * LOOP_DT))
                        elif current_ramped_speed > target_speed:
                            current_ramped_speed = max(target_speed, current_ramped_speed - (MAX_DECELERATION * LOOP_DT))

                        ACCEPTANCE_RADIUS = max(2.5, current_ramped_speed * 0.9) if not is_last_wp else 2.0

                        if dist_xy < ACCEPTANCE_RADIUS:
                            wp_physically_captured = True
                            if is_last_wp:
                                self.drone.motion_ref_handler.speed.send_speed_command_with_yaw_speed(
                                    twist=[0.0, 0.0, 0.0], twist_frame_id='earth', yaw_speed=0.0
                                )
                            break

                        overshoot_gate = max(ACCEPTANCE_RADIUS * 1.5, 8.0)
                        if best_dist_to_goal < overshoot_gate and dist_xy > best_dist_to_goal + 3.0:
                            wp_physically_captured = True
                            if is_last_wp:
                                self.drone.motion_ref_handler.speed.send_speed_command_with_yaw_speed(
                                    twist=[0.0, 0.0, 0.0], twist_frame_id='earth', yaw_speed=0.0
                                )
                            break

                        best_dist_to_goal = min(best_dist_to_goal, dist_xy)

                        if current_time - self.last_check_time > 1.0:
                            if (self.dist_at_last_check - dist_xy) < 0.5:
                                stagnation_ticks += 1
                            else:
                                stagnation_ticks = 0

                            self.dist_at_last_check = dist_xy
                            self.last_check_time = current_time

                        elapsed = current_time - wp_start_time - paused_duration

                        if (elapsed > dynamic_timeout) or (stagnation_ticks > 15):
                            self.get_logger().error(f"[{self.drone_id}] ФАТАЛЬНАЯ СТАГНАЦИЯ. Дрон застрял! dist={dist_xy:.1f}m")
                            critical_drone_failure = True
                            break

                        safe_dist_xy = max(dist_xy, 0.01)
                        v_xy = (vec_to_goal[:2] / safe_dist_xy) * current_ramped_speed

                        MAX_VZ = 3.0
                        K_P_Z = 1.0
                        z_err = self.flight_altitude - curr_pos[2]
                        v_z = np.clip(z_err * K_P_Z, -MAX_VZ, MAX_VZ)

                        self.drone.motion_ref_handler.speed.send_speed_command_with_yaw_speed(
                            twist=[float(v_xy[0]), float(v_xy[1]), float(v_z)],
                            twist_frame_id='earth',
                            yaw_speed=0.0
                        )

                        self.log_speed_sample(current_ramped_speed)
                        self.interruptible_sleep(LOOP_DT)

                except Exception as e:
                    self.get_logger().error(f"[{self.drone_id}] Ошибка навигации: {e}. Пропускаю сектор.")
                    sector_aborted = True
                    break

                if critical_drone_failure:
                    self.get_logger().error(f"[{self.drone_id}] КРИТИЧЕСКИЙ СБОЙ на точке {idx+1}/{len(waypoints)}.")
                    break

                if not wp_physically_captured:
                    missed_waypoints_count += 1
                    self.get_logger().warn(f"[{self.drone_id}] Точка {idx+1} НЕ ЗАХВАЧЕНА. Пропущено: {missed_waypoints_count}")

                if is_lost:
                    if idx % 2 == 1 or idx == len(waypoints) - 1:
                        self.get_logger().info(f"[{self.drone_id}] Сектор перебит. Выход на точке {idx+1}/{len(waypoints)}")
                        sector_aborted = True
                        break

            if critical_drone_failure:
                self.get_logger().error(f"[{self.drone_id}] ИНИЦИИРУЮ СУИЦИД УЗЛА. Отдаю все задачи рою.")
                with self.lock:
                    self.current_state = self.STATE_EMERGENCY
                    self.emergency_land_triggered = True
                    self.bundle.clear()
                    for i in range(self.num_tasks):
                        if self.winning_agents[i] == self.drone_id:
                            self.my_bids[i] = 0.0
                            self.winning_agents[i] = "none"
                    self.broadcast_packet()
                self.abort_mission_event.set()
                return

            if self.abort_mission_event.is_set():
                break

            if sector_aborted:
                with self.lock:
                    if target_sector in self.bundle:
                        self.bundle.remove(target_sector)
                    if self.winning_agents[target_sector] == self.drone_id:
                        self.winning_agents[target_sector] = "none"
                        self.my_bids[target_sector] = 0.0
                        self.get_logger().warn(
                            f"[{self.drone_id}] Сектор {target_sector} ABORTED. Возвращаю в пул нераспределённых."
                        )
                    else:
                        self.get_logger().info(
                            f"[{self.drone_id}] Сектор {target_sector} передан новому владельцу ({self.winning_agents[target_sector]})."
                        )
                    self.broadcast_packet()
                continue

            with self.lock:
                self.my_bids[target_sector] = 99999.0
                self.winning_agents[target_sector] = "DONE"
                if target_sector in self.bundle:
                    self.bundle.remove(target_sector)
                self.get_logger().info(f"[{self.drone_id}] СЕКТОР {target_sector} ЗАВЕРШЕН (DONE).")
                self.broadcast_packet()

        if not self.abort_mission_event.is_set() and not self.emergency_land_triggered:
            self.get_logger().info(f"[{self.drone_id}] Все задачи выполнены. Штатная посадка.")
            with self.lock:
                for i in range(self.num_tasks):
                    if self.winning_agents[i] == self.drone_id and i not in self.bundle:
                        self.winning_agents[i] = "none"
                        self.my_bids[i] = 0.0
                self.current_state = self.STATE_DONE
                self.broadcast_packet()
            try:
                self.drone.land(speed=0.5)
            except Exception:
                pass


def main(args=None):
    rclpy.init(args=args)
    cli_args = remove_ros_args(sys.argv)
    drone_id = cli_args[1] if len(cli_args) > 1 else 'drone0'
    swarm_size = int(cli_args[2]) if len(cli_args) > 2 else 10

    node = DecentralizedSwarmNode(drone_id, swarm_size)

    def exit_gracefully(signum, frame):
        node.get_logger().error(f"[{node.drone_id}] МОЗГ УБИТ (Сигнал {signum})! Взведен флаг экстренной посадки.")
        node.current_state = node.STATE_EMERGENCY
        node.emergency_land_triggered = True
        node.abort_mission_event.set()

        def harakiri():
            wallclock.sleep(2.0)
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
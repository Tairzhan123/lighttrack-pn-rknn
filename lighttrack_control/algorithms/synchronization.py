from collections import deque
import bisect
import math

class AttitudeSynchronizer:
    def __init__(self, max_history=100):
        # Stores tuples of (timestamp, data)
        self.history = deque(maxlen=max_history)
        self.synchronized = True  # Explicitly disabled by the live MAVLink reader until TIMESYNC locks.
        self.epoch = 0
        self.time_uncertainty_s = None
        

    def add_sample(self, timestamp, data):
        if (not math.isfinite(timestamp) or not all(math.isfinite(v) for v in data)
                or (self.history and timestamp <= self.history[-1][0])):
            return False
        self.history.append((timestamp, data))
        while self.history and (timestamp - self.history[0][0] > 1.0):
            self.history.popleft()
        return True

    def reset(self, *, synchronized=False):
        self.history.clear()
        self.synchronized = synchronized
        self.epoch += 1

    def snapshot(self):
        """Copy on the event loop; the inference worker never reads a live deque."""
        result = AttitudeSynchronizer(self.history.maxlen)
        result.history.extend(self.history)
        result.synchronized = self.synchronized
        result.epoch = self.epoch
        result.time_uncertainty_s = self.time_uncertainty_s
        return result

    def get_at_time(self, target_time, max_diff=0.1):
        if not self.history:
            print("NO HISTORY!!!!!!!!!!!!!!!!!")
            return None
        
        # Use bisect to find the insertion point for fast lookup (O(log N))
        # instead of iterating through the whole list (O(N))
        times = [x[0] for x in self.history]
        idx = bisect.bisect_left(times, target_time)
        
        # Check surrounding indices for the closest match
        candidates = []
        if idx < len(self.history):
            candidates.append(self.history[idx])
        if idx > 0:
            candidates.append(self.history[idx-1])
            
        if not candidates:
            return None
            
        closest = min(candidates, key=lambda x: abs(x[0] - target_time))

        
        if abs(closest[0] - target_time) > max_diff:
            print("Big ts diff")
            return None
            
        return closest[1] # Return the data

    def get_interpolated_at_time(self, target_time, max_diff=0.2):
        if not self.synchronized:
            return None
        if len(self.history) < 2:
            return (self.history[0][1] if self.history
                    and abs(target_time-self.history[0][0]) < 1e-6 else None)

        times = [x[0] for x in self.history]

        if target_time <= times[0]:
            return self.history[0][1] if abs(target_time-times[0]) < 1e-6 else None
        if target_time >= times[-1]:
            return self.history[-1][1] if abs(target_time-times[-1]) < 1e-6 else None

        idx = bisect.bisect_right(times, target_time)
        
        t1, data1 = self.history[idx - 1]
        t2, data2 = self.history[idx]

        if (t2 - t1) > max_diff:
            print("[SYNC] Interpolation gap too large")
            return None

        weight = (target_time - t1) / (t2 - t1)

        # Unpack the tuples explicitly for clean mathematical readability
        r1, p1, y1, rs1, ps1, ys1 = data1
        r2, p2, y2, rs2, ps2, ys2 = data2

        # Linear interpolation math using unpacked tuple variables
        roll       = r1 + weight * (r2 - r1)
        pitch      = p1 + weight * (p2 - p1)
        yaw_delta = math.atan2(math.sin(y2 - y1), math.cos(y2 - y1))
        yaw_unwrapped = y1 + weight * yaw_delta
        yaw = math.atan2(math.sin(yaw_unwrapped), math.cos(yaw_unwrapped))
        rollspeed  = rs1 + weight * (rs2 - rs1)
        pitchspeed = ps1 + weight * (ps2 - ps1)
        yawspeed   = ys1 + weight * (ys2 - ys1)

        # Return a plain tuple matching the structure of data1 and data2
        return (roll, pitch, yaw, rollspeed, pitchspeed, yawspeed)

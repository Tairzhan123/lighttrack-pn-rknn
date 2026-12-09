"""FCU boot clock to host monotonic time, using matched MAVLink TIMESYNC replies."""
from collections import deque
import math


class ClockSync:
    MAX_RTT = .050
    MAX_AGE = 5.0
    FUTURE_TOLERANCE = .002
    MAX_SAMPLE_STEP = .010

    def __init__(self):
        self.generation = 0
        self.reset()

    def reset(self):
        self.generation += 1
        self.pending = {}
        self.samples = deque(maxlen=32)
        self.offset = None
        self.uncertainty = None
        self.last_reply = None
        self.last_boot_ms = None
        self.wraps = 0
        self.last_mapped = None
        self.rejected = 0
        self.last_rtt = None
        self.last_rejection = None

    def request(self, now):
        self.pending = {key: sent for key, sent in self.pending.items() if now-sent < 1.}
        token = int(now*1e9)
        self.pending[token] = now
        return token

    def invalidate(self):
        """Reacquire synchronization without losing an ATTITUDE rollover epoch."""
        boot, wraps = self.last_boot_ms, self.wraps
        self.reset()
        self.last_boot_ms, self.wraps = boot, wraps

    def observe(self, token, remote_ns, received):
        sent = self.pending.pop(token, None)
        if sent is None or not isinstance(remote_ns, int) or remote_ns <= 0:
            self.rejected += 1
            self.last_rejection = 'unmatched_or_invalid_reply'
            return False
        rtt = received-sent
        self.last_rtt = rtt
        if not 0 <= rtt <= self.MAX_RTT:
            self.rejected += 1
            self.last_rejection = 'round_trip_time'
            return False
        offset = (sent+received)/2.-remote_ns/1e9
        if self.offset is not None and abs(offset-self.offset) > self.MAX_SAMPLE_STEP:
            # Do not drag an established mapping towards a queueing outlier.
            self.rejected += 1
            self.last_rejection = 'offset_discontinuity'
            return False
        self.samples.append((received, rtt, offset))
        self.samples = deque((s for s in self.samples if received-s[0] <= self.MAX_AGE), maxlen=32)
        best = min(self.samples, key=lambda sample: sample[1])
        if self.offset is not None and self.last_reply is not None and len(self.samples) > 3:
            limit = .001*max(0., received-self.last_reply)
            self.offset += max(-limit, min(limit, best[2]-self.offset))
        else:
            self.offset = best[2]
        self.uncertainty = best[1]/2.+.001+abs(best[2]-self.offset)
        self.last_reply = received
        self.last_rejection = None
        return True

    def locked(self, now):
        recent = [s for s in self.samples if now-s[0] <= self.MAX_AGE]
        return len(recent) >= 3 and self.last_reply is not None and 0 <= now-self.last_reply <= self.MAX_AGE

    def boot_seconds(self, boot_ms, received=None):
        if not isinstance(boot_ms, int) or not 0 <= boot_ms < 2**32:
            return None
        if self.last_boot_ms is not None and boot_ms < self.last_boot_ms:
            if self.last_boot_ms > 2**32-60000 and boot_ms < 60000:
                self.wraps += 1
            elif self.last_boot_ms-boot_ms > 1000:
                self.reset()  # FCU reboot: old exchanges and predictions are invalid.
            else:
                return None  # Duplicate/reordered telemetry is not a clock reset.
        if self.last_boot_ms == boot_ms:
            return None
        self.last_boot_ms = boot_ms
        if received is not None and self.offset is not None:
            # A companion may start after the FCU's first uint32 rollover.
            remote_now = received-self.offset
            self.wraps = max(self.wraps, int(round((remote_now-boot_ms/1000.)/(2**32/1000.))))
        return (boot_ms+self.wraps*2**32)/1000.

    def map_time(self, boot_seconds, received):
        if boot_seconds is None or not self.locked(received):
            return None
        mapped = boot_seconds+self.offset
        if (not math.isfinite(mapped) or mapped > received+self.FUTURE_TOLERANCE
                or (self.last_mapped is not None and mapped <= self.last_mapped)):
            self.rejected += 1
            self.last_rejection = 'future_or_reversed_telemetry'
            return None
        self.last_mapped = mapped
        return mapped

    def diagnostics(self, now):
        return dict(synchronized=self.locked(now), offset_s=self.offset,
                    uncertainty_s=self.uncertainty, rejected=self.rejected,
                    last_rtt_s=self.last_rtt, last_rejection=self.last_rejection,
                    generation=self.generation,
                    reply_age_s=None if self.last_reply is None else now-self.last_reply)

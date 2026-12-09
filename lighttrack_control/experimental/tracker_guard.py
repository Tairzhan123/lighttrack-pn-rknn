"""Experimental box validation, also runnable without camera/FCU/RKNN hardware.

Run ``python3 -m lighttrack_control.experimental.tracker_guard --demo`` or
``--replay flight.jsonl --config configs/runtime.json``. Replay validates saved
measurements; it does not reproduce neural inference or prove target identity.
"""

from collections import deque
from copy import deepcopy
import math

from lighttrack_control.config import TrackerGuardConfig


class BoxGuard:
    """Two-stage, transactional checks against accepted capture-time history.

    Size/aspect slack is measured against the history, not compounded per frame.
    Centers in that history are shifted by the tracker's camera-rotation offset.
    Partial boxes and rejected scales can provide validated centers, keeping
    search crops moving while scale and control recovery remain inhibited.
    """

    def __init__(self, config=None):
        self.config = config or TrackerGuardConfig()

    def reset(self, center, size, timestamp, width, height):
        self.width, self.height = width, height
        self.center = tuple(map(float, center))
        # An oversized user selection may still supply a usable center. Keep
        # the search footprint inside the existing downstream size limits.
        self.size = (min(float(size[0]), width, 800.), min(float(size[1]), height, 600.))
        self.history = deque([(float(timestamp), self.center, self.size)])
        self.last_full_time = float(timestamp)
        self.last_center_time = float(timestamp)
        self.last_frame_time = None
        self.timestamp = float(timestamp)
        self.recovery_started = None
        self.lost_reason = None
        self.context_error = None
        self.selected_track_id = None
        self.needs_reacquisition = False
        self.candidate_history = deque()
        self.candidate_started = None

    def _clear_candidates(self):
        self.candidate_history.clear()
        self.candidate_started = None

    def _start_reacquisition(self):
        self.needs_reacquisition = True
        self.recovery_started = None
        self._clear_candidates()

    def shift(self, dx, dy):
        if not all(math.isfinite(v) for v in (dx, dy)):
            self.lost_reason = 'invalid_egomotion'
            return
        self.center = self.center[0] + dx, self.center[1] + dy
        self.history = deque((t, (p[0]+dx, p[1]+dy), s) for t, p, s in self.history)

    def begin_frame(self, timestamp):
        self.context_error = None
        if isinstance(timestamp, bool) or not isinstance(timestamp, (int, float)) or not math.isfinite(timestamp):
            self.context_error = 'invalid_timestamp'
            return
        if self.last_frame_time is not None:
            if timestamp <= self.last_frame_time:
                self.context_error = 'non_increasing_timestamp'
                return
            if timestamp - self.last_frame_time > self.config.max_frame_gap_s:
                self._start_reacquisition()
        self.timestamp = float(timestamp)
        self.last_frame_time = self.timestamp
        if (self.timestamp-self.last_center_time > self.config.lost_timeout_s
                and not self.needs_reacquisition):
            self._start_reacquisition()
        # Keep one observation preceding the window, so a sustained ramp cannot
        # evade a test by displacing every older reference at the same rate.
        while len(self.history) > 1 and self.history[1][0] < self.timestamp-self.config.window_s:
            self.history.popleft()

    def check(self, center, size, confidence, stage='neural', *, validate_partial_size=False,
              center_only=False, references=None):
        """Return (reason or None, full visibility), without accepting anything."""
        if self.lost_reason or self.context_error:
            return self.lost_reason or self.context_error, False
        try:
            x, y = map(float, center)
            w, h = map(float, size)
            confidence = float(confidence)
            values = x, y, w, h, confidence
        except (TypeError, ValueError, OverflowError):
            return f'{stage}:invalid_box', False
        if not all(math.isfinite(v) for v in values) or w < 4 or h < 4:
            return f'{stage}:invalid_box', False
        if confidence < self.config.min_confidence:
            return f'{stage}:low_confidence', False
        if not (0 <= x < self.width and 0 <= y < self.height):
            return f'{stage}:center_outside', False
        margin = self.config.edge_margin_px
        full = (x-w/2 >= margin and y-h/2 >= margin
                and x+w/2 <= self.width-1-margin and y+h/2 <= self.height-1-margin)
        # Test displacement against the most recently accepted center. A size
        # increase in the current candidate must not enlarge its own jump budget.
        dt = min(max(0., self.timestamp-self.last_center_time), self.config.window_s)
        diagonal = max(8., math.hypot(*self.size))
        distance = math.hypot(x-self.center[0], y-self.center[1]) / diagonal
        if distance > self.config.center_slack + self.config.max_center_speed_boxes_s*dt:
            return f'{stage}:center_jump', full
        if center_only:
            return None, full
        # Match the estimator/state machine's existing absolute size limits.
        if w > min(self.width,800) or h > min(self.height,600):
            return f'{stage}:oversized_box', False
        if full or validate_partial_size:
            for t, _, old_size in self.history if references is None else references:
                dt = min(max(0., self.timestamp-t), self.config.window_s)
                size_limit = math.log(self.config.size_slack) + self.config.max_size_log_rate*dt
                if any(abs(math.log(new/old)) > size_limit for new, old in zip((w, h), old_size)):
                    return f'{stage}:size_rate', full
                aspect_delta = abs(math.log((w/h)/(old_size[0]/old_size[1])))
                aspect_limit = math.log(self.config.aspect_slack) + self.config.max_aspect_log_rate*dt
                if aspect_delta > aspect_limit:
                    return f'{stage}:aspect_rate', full
        return None, full

    def assess(self, center, size, confidence):
        """Check a candidate and, when needed, accumulate a new size baseline.

        A size-only failure can update the center. Replacing an old scale
        baseline needs a sustained sequence passing the same rate/aspect checks;
        an eruption cannot become valid merely by repeating for long enough.
        """
        reason, full = self.check(center, size, confidence)
        center_reason, _ = self.check(center, size, confidence, center_only=True)
        if center_reason is not None or not full or reason == 'neural:oversized_box':
            self._clear_candidates()
            return reason, full, False
        if reason is None and not self.needs_reacquisition:
            self._clear_candidates()
            return None, full, False
        if self.candidate_history:
            candidate_reason, _ = self.check(center, size, confidence,
                                             references=self.candidate_history)
            if candidate_reason is not None:
                self._clear_candidates()
        if self.candidate_started is None:
            self.candidate_started = self.timestamp
        self.candidate_history.append((self.timestamp, tuple(center), tuple(size)))
        while (len(self.candidate_history) > 1
               and self.candidate_history[1][0] < self.timestamp-self.config.window_s):
            self.candidate_history.popleft()
        if self.timestamp-self.candidate_started >= self.config.reacquire_s:
            return None, full, True
        return reason or 'reacquiring_box', full, False

    def health(self, status, reason, *, measurement_valid=False, scale_valid=False, ready=False):
        return dict(status=status, reason=reason, measurement_valid=measurement_valid,
                    scale_valid=scale_valid, control_ready=ready,
                    requires_reselection=self.lost_reason is not None,
                    selected_track_id=self.selected_track_id)

    def reject(self, reason):
        self.recovery_started = None
        self._clear_candidates()
        return self.health('lost' if self.lost_reason else 'rejected', reason)

    def commit(self, center, size, full, *, scale_reason=None, rebase=False):
        self.center = tuple(map(float, center))
        self.last_center_time = self.timestamp
        if not full:
            self.recovery_started = None
            status = ('partial' if scale_reason is None else
                      'recovering' if scale_reason == 'reacquiring_box' else 'position_only')
            return self.health(status, scale_reason or 'box_at_edge', measurement_valid=True)
        if rebase:
            self.history.clear()
            self.recovery_started = None
            self.needs_reacquisition = False
        self._clear_candidates()
        self.size = tuple(map(float, size))
        self.history.append((self.timestamp, self.center, self.size))
        self.last_full_time = self.timestamp
        if self.recovery_started is None:
            self.recovery_started = self.timestamp
        ready = self.timestamp-self.recovery_started >= self.config.recovery_s
        health = self.health('healthy' if ready else 'recovering',
                             'accepted' if ready else 'validating_box',
                             measurement_valid=True, scale_valid=True, ready=ready)
        health['size_reacquired'] = rebase
        return health


class GuardedTracker:
    """Optional adapter called by Lighttrack before its legacy clamping/filtering.

    The experimental path owns one selected Kalman track and freezes the initial
    template. Filter updates are made on a trial copy and committed only after
    the final box passes the same checks as the neural measurement.
    """

    def __init__(self, config):
        self.guard = BoxGuard(config)
        self.config = config

    def reset(self, center, size, timestamp, width, height):
        self.guard.reset(center, size, timestamp, width, height)
        self.filter_timestamp = timestamp

    def shift(self, dx, dy):
        self.guard.shift(dx, dy)

    def invalidate(self, reason):
        self.guard.lost_reason = reason

    def on_clock_epoch_changed(self, timestamp):
        """Require fresh control_ready validation after a brief TIMESYNC blip without permanent lockout."""
        self.guard.recovery_started = None
        self.guard._clear_candidates()
        self.filter_timestamp = float(timestamp)

    def process(self, owner, state, timestamp, center, size, confidence, parameters):
        import numpy as np

        g = self.guard
        g.begin_frame(timestamp)
        reason, full, rebase = g.assess(center, size, confidence)
        center_reason, _ = g.check(center, size, confidence, center_only=True)
        state['guard_candidate_box'] = tuple(map(float, (*center, *size)))
        state.pop('guard_kalman_candidate_box', None)
        owner.kalman_observations.clear()
        health = None
        if center_reason is None:
            selected = next((t for t in owner.kalman_tracked_objects
                             if t.id == g.selected_track_id), None)
            if g.selected_track_id is not None and selected is None:
                g.lost_reason = center_reason = 'selected_track_lost'
            elif selected is None:
                # Seed from the trusted selection, then apply this measurement
                # on a trial copy, just like subsequent frames.
                owner.add_track(owner.kalman_tracked_objects, (*g.center, *g.size))
                selected = owner.kalman_tracked_objects[-1]
                g.selected_track_id = selected.id
            if center_reason is None:
                trial = deepcopy(selected)
                use_size = reason is None and full
                measured_size = size if use_size else g.size
                if not use_size or rebase:
                    trial.kf.x[4, 0], trial.kf.x[6, 0] = measured_size
                    trial.kf.x[5, 0] = trial.kf.x[7, 0] = 0.
                else:
                    # Damp linear box-size velocities so transient jitter never snowballs into inflation.
                    trial.kf.x[5, 0] *= 0.2
                    trial.kf.x[7, 0] *= 0.2
                trial.step((*center, *measured_size), dt=max(.001, timestamp-self.filter_timestamp))
                trial.n_coasts = 0
                output = tuple(map(float, trial.k_coords_float()))
                state['guard_kalman_candidate_box'] = output
                if not use_size:
                    trial.kf.x[4, 0], trial.kf.x[6, 0] = g.size
                    trial.kf.x[5, 0] = trial.kf.x[7, 0] = 0.
                    output = (*output[:2], *g.size)
                references = [(timestamp, tuple(center), tuple(size))] if rebase else None
                filter_reason, output_full = g.check(output[:2], output[2:], confidence, 'kalman',
                                                      validate_partial_size=True, references=references)
                if filter_reason is None:
                    # Partial observations never change the search size, even
                    # if a former filter size velocity would predict growth.
                    if not (use_size and output_full):
                        trial.kf.x[4, 0], trial.kf.x[6, 0] = g.size
                        trial.kf.x[5, 0] = trial.kf.x[7, 0] = 0.
                        output = (*output[:2], *g.size)
                    health = g.commit(output[:2], output[2:], use_size and output_full,
                                      scale_reason=reason, rebase=rebase)
                    owner.kalman_tracked_objects = [trial]
                    self.filter_timestamp = timestamp
                    if health['scale_valid']:
                        owner.tracking_history.append(dict(zip(('x','y','width','height'), output)))
                else:
                    # Discard the bad filter trial, but retain a neural center
                    # that independently passed the position checks.
                    g.reject(filter_reason)
                    health = g.commit(center, g.size, False, scale_reason=filter_reason)
        if center_reason is not None:
            health = g.reject(center_reason)
        # Publish validated centers and accepted/held dimensions for search and
        # display. Raw proposals remain separate diagnostic geometry.
        state['target_pos'] = np.array(g.center)
        state['target_sz'] = np.array(g.size)
        owner.prev_target_sz = np.array(g.size)
        owner.im_for_train = None
        state['cls_score'] = float(confidence)
        state['p'] = parameters
        state['kalman_boxes'] = owner.kalman_tracked_objects
        state['tracking_health'] = health
        return state


def main(argv=None):
    """Standalone demo/log replay; never connects to flight hardware."""
    import argparse
    from collections import Counter
    import json
    import sys
    from lighttrack_control.config import AppConfig

    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--demo', action='store_true')
    mode.add_argument('--replay', help='Flight JSONL containing saved box measurements')
    parser.add_argument('--config', help='Use tracker_guard thresholds from this runtime JSON')
    args = parser.parse_args(argv)
    config = AppConfig.load(args.config).tracker_guard if args.config else TrackerGuardConfig()
    guard = BoxGuard(config)
    counts = Counter()
    if args.demo:
        # A steady 10%/frame ramp passes the old clamp; the window gate rejects it.
        records = [dict(vis_timestamp=i/30., neural_center=(640.,360.),
                        neural_size=(100.*1.1**i, 100.*1.1**i), confidence=.73,
                        camera_width=1280, camera_height=720) for i in range(20)]
    else:
        records = None
    stream = open(args.replay) if args.replay else None
    try:
        initialized = False
        have_tracking_measurements = False
        source = records if records is not None else (json.loads(line) for line in stream if line.strip())
        for envelope in source:
            stage = envelope.get('stage')
            if stage == 'session_start':
                initialized = False
                have_tracking_measurements = False
                continue
            row = envelope.get('data', envelope)
            t = row.get('vis_timestamp')
            center = row.get('neural_center')
            size = row.get('neural_size')
            if t is None or center is None or size is None:
                continue
            if stage == 'tracking':
                have_tracking_measurements = True
            elif stage == 'estimation' and have_tracking_measurements:
                # New logs save both stages for one frame; replay it only once.
                continue
            if not initialized:
                guard.reset(center, size, t, row.get('camera_width',1280), row.get('camera_height',720))
                initialized = True
            else:
                guard.shift(*(row.get('egomotion_offset') or (0.,0.)))
            guard.begin_frame(t)
            confidence = row.get('confidence',0.)
            reason, full, rebase = guard.assess(center, size, confidence)
            center_reason, _ = guard.check(center,size,confidence,center_only=True)
            final = row.get('guard_kalman_candidate_box')
            if final is None and row.get('tracker_output_center') is not None:
                final = (*row['tracker_output_center'], *row['target_size'])
            if reason is None and final is not None and not rebase:
                reason, output_full = guard.check(final[:2], final[2:],
                                                  row.get('confidence',0.), 'kalman',
                                                  validate_partial_size=True)
                full = full and output_full
            if center_reason is not None:
                health = guard.reject(center_reason)
            elif reason is not None:
                health = guard.commit(center,guard.size,False,scale_reason=reason)
            else:
                accepted_center = final[:2] if final is not None and not rebase else center
                accepted_size = final[2:] if final is not None and not rebase else size
                health = guard.commit(accepted_center,accepted_size,full,rebase=rebase)
            counts[health['status']] += 1
            print(json.dumps(dict(vis_timestamp=t, tracking_health=health)))
    finally:
        if stream is not None:
            stream.close()
    print(json.dumps(dict(summary=dict(counts))), file=sys.stderr)
    return 0 if counts else 1


if __name__ == '__main__':
    raise SystemExit(main())

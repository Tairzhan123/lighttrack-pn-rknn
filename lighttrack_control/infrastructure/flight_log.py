"""Armed/tracking JSONL records and durable per-run recorder health."""
import asyncio
import json
from contextlib import ExitStack
import logging
import math
import os
import sys
from numbers import Integral, Real
from pathlib import Path
import queue
import threading
import time
from datetime import datetime, timezone
from uuid import uuid4

logger = logging.getLogger(__name__)


def _json_value(value):
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items()}
    if hasattr(value, 'tolist'):
        return _json_value(value.tolist())
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    return str(value)


class FlightLog:
    HEARTBEAT_TIMEOUT = 3.0
    STATUS_INTERVAL = 5.0
    POLL_INTERVAL = 0.2
    START_TIMEOUT = 5.0

    def __init__(self, config, *, static_debug=False):
        self.enabled = config.enabled
        self.directory = Path(config.directory).expanduser().resolve()
        self.sync_interval_s = config.sync_interval_s
        self.static_debug = static_debug
        self.armed = False
        self.tracking = False
        self.system_state = None
        self.flight_mode_id = None
        self._armed_at = float('-inf')
        self._tracking_event = float('-inf')
        self._tracking_started_at = float('-inf')
        self._last_state_event = float('-inf')
        self._heartbeat_at = float('-inf')
        self._session_id = None
        self._queue = queue.Queue(maxsize=4096)
        self._thread = None
        self._closed = False
        self._failed = False
        self.dropped_records = 0
        self.written_records = 0
        self.serialization_errors = 0
        self.synced_records = 0
        self.rejected_old_records = 0
        self.last_error = None
        self._last_sync = None
        self._last_write = None
        self._last_sync_utc = None
        self._last_status_write = float('-inf')
        self._storage_ready = False
        self._ready = threading.Event()
        self._stop_requested = threading.Event()
        self._force_sync = threading.Event()
        self._status_changed = threading.Event()
        self._stages = {}
        self._started_utc = datetime.now(timezone.utc).isoformat()
        self._started_monotonic = time.monotonic()
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
        self.run_id = f'{stamp}-{uuid4().hex[:8]}'
        self.status_path = self.directory / f'logging-{self.run_id}.status.json'
        self.path = None

    async def start(self):
        """Check durable storage before hardware starts; never block the loop."""
        if not self.enabled:
            logger.info('Flight logging disabled by configuration')
            return
        self._ensure_writer()
        deadline = asyncio.get_running_loop().time() + self.START_TIMEOUT
        while not self._ready.is_set():
            if asyncio.get_running_loop().time() >= deadline:
                raise OSError('Timed out checking flight log storage')
            await asyncio.sleep(.01)
        if self._failed:
            raise OSError(f'Flight log storage unavailable: {self.last_error}')
        logger.info('Flight logging ready: directory=%s sync_interval_s=%s status=%s',
                    self.directory, self.sync_interval_s, self.status_path)

    def diagnostics(self):
        """A cheap memory-only snapshot for status messages and video overlays."""
        now = time.monotonic()
        age = now - self._heartbeat_at
        if not self.enabled:
            state = 'disabled'
        elif self._failed:
            state = 'failed'
        elif self._closed:
            state = 'closed'
        elif self._heartbeat_at == float('-inf'):
            state = 'waiting_for_heartbeat'
        elif age > self.HEARTBEAT_TIMEOUT:
            state = 'heartbeat_stale'
        elif not self.armed:
            state = 'waiting_for_arming'
        elif not self.tracking:
            state = 'waiting_for_tracking'
        elif self.written_records == 0:
            state = 'waiting_for_records'
        elif (self.written_records > self.synced_records or not self._queue.empty()) and (
                now-(self._last_sync if self._last_sync is not None else self._started_monotonic)
                > max(3., 2*self.sync_interval_s)):
            state = 'writer_stalled'
        elif self._last_write is not None and now-self._last_write > self.HEARTBEAT_TIMEOUT:
            state = 'no_recent_records'
        else:
            state = 'recording'
        return dict(state=state, enabled=self.enabled, storage_ready=self._storage_ready,
            armed=self.armed, tracking_active=self.tracking,
            heartbeat_age_s=age if math.isfinite(age) else None,
            system_state=self.system_state, flight_mode_id=self.flight_mode_id,
            run_id=self.run_id, flight_log_path=str(self.path) if self.path else None,
            written_records=self.written_records, synced_records=self.synced_records,
            dropped_records=self.dropped_records, serialization_errors=self.serialization_errors,
            rejected_old_records=self.rejected_old_records, queue_size=self._queue.qsize(),
            sync_interval_s=self.sync_interval_s, last_sync_utc=self._last_sync_utc,
            last_record_age_s=None if self._last_write is None else now-self._last_write,
            last_error=self.last_error)

    def _ensure_writer(self):
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._write, name='flight-log', daemon=True)
        try:
            self._thread.start()
        except RuntimeError as exc:
            self._failed = True
            self.last_error = str(exc)
            self._ready.set()
            logger.exception('Could not start flight log writer')

    def _boundary_changed(self):
        self._status_changed.set()
        self._force_sync.set()

    def set_armed(self, armed, *, timestamp, mode_id):
        """Called directly by the sole reader, only for the selected FC heartbeat."""
        if timestamp < self._heartbeat_at:
            return
        changed = (armed != self.armed or mode_id != self.flight_mode_id
                   or timestamp-self._heartbeat_at > self.HEARTBEAT_TIMEOUT)
        self._heartbeat_at = timestamp
        self.flight_mode_id = mode_id
        if armed and not self.armed:
            self._armed_at = timestamp
        self.armed = armed
        self._update_session()
        if changed:
            self._boundary_changed()

    async def on_tracking_start(self, event):
        if event.timestamp <= self._tracking_event:
            return
        self._tracking_event = event.timestamp
        self._tracking_started_at = event.timestamp
        self.tracking = True
        self._session_id = None  # New selection, even if tracking was already active.
        self._update_session()
        self._boundary_changed()

    async def on_tracking_stop(self, event):
        if event.timestamp < self._tracking_event:
            return
        self._tracking_event = event.timestamp
        self.tracking = False
        self._update_session()
        self._boundary_changed()

    async def on_state_changed(self, event):
        if event.timestamp < self._last_state_event:
            return
        self._last_state_event = event.timestamp
        self.system_state = event.data.name
        self._status_changed.set()
        self.record('state_changed', event_timestamp=event.timestamp)

    def _update_session(self):
        if not self.armed or not self.tracking:
            self._session_id = None
        elif self._session_id is None:
            self._session_id = uuid4().hex
            self.record('session_start', tracking_started_at=self._tracking_started_at)

    def record(self, stage, **data):
        now = time.monotonic()
        if (not self.enabled or self._closed or self._failed or not self.armed
                or not self.tracking or now - self._heartbeat_at > self.HEARTBEAT_TIMEOUT):
            return
        # Ignore work from before this selection/arming interval.
        timestamp = data.get('vis_timestamp', data.get('imu_timestamp', now))
        if timestamp < max(self._tracking_started_at, self._armed_at):
            self.rejected_old_records += 1
            return
        try:
            snapshot = _json_value(data)
        except Exception:
            self.serialization_errors += 1
            logger.exception('Flight log snapshot failed for stage %s', stage)
            return
        row = dict(schema_version=1, stage=stage, session_id=self._session_id, run_id=self.run_id,
                   recorded_monotonic=now, utc=datetime.now(timezone.utc).isoformat(),
                   armed=self.armed, tracking_active=self.tracking,
                   system_state=self.system_state, flight_mode_id=self.flight_mode_id,
                   static_debug=self.static_debug, heartbeat_age_s=now-self._heartbeat_at,
                   dropped_records=self.dropped_records, data=snapshot)
        if self.path is None:
            self.path = self.directory / f'flight-{self.run_id}.jsonl'
        try:
            self._queue.put_nowait(row)
        except queue.Full:
            self.dropped_records += 1
            if self.dropped_records == 1:
                logger.warning('Flight log queue full; dropping diagnostics without blocking control')
            return
        # No data file is created before the first valid armed/tracking record.
        self._ensure_writer()

    @staticmethod
    def _sync_directory(directory):
        if os.name != 'posix':
            return
        fd = os.open(str(directory), os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0))
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    def _prepare_directory(self):
        missing = []
        directory = self.directory
        while not directory.exists():
            missing.append(directory)
            directory = directory.parent
        self.directory.mkdir(parents=True, exist_ok=True)
        # Persist newly created directory entries, including a new logs folder.
        for directory in reversed(missing):
            self._sync_directory(directory.parent)

    def _sync_output(self, output):
        output.flush()
        os.fsync(output.fileno())
        self.synced_records = self.written_records
        self._last_sync = time.monotonic()
        self._last_sync_utc = datetime.now(timezone.utc).isoformat()

    def _write_status(self):
        status = self.diagnostics()
        status.update(schema_version=1, started_utc=self._started_utc,
            updated_utc=datetime.now(timezone.utc).isoformat(), pid=os.getpid(),
            python_executable=sys.executable, logger_source=__file__,
            working_directory=os.getcwd(), recorder_version=2,
            static_debug=self.static_debug, stages=dict(self._stages))
        temporary = self.status_path.with_suffix('.tmp')
        with temporary.open('w', encoding='utf-8') as output:
            json.dump(_json_value(status), output, allow_nan=False, separators=(',', ':'))
            output.write('\n')
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, self.status_path)
        self._sync_directory(self.directory)
        self._last_status_write = time.monotonic()
        level = logging.WARNING if status['state'] in ('failed', 'writer_stalled', 'heartbeat_stale') else logging.INFO
        logger.log(level, 'Flight logging status=%s armed=%s tracking=%s written=%d synced=%d dropped=%d file=%s',
            status['state'], self.armed, self.tracking, self.written_records,
            self.synced_records, self.dropped_records, self.path)

    def _write(self):
        try:
            self._prepare_directory()
            self._storage_ready = True
            self._write_status()
            self._ready.set()
            with ExitStack() as resources:
                output = None
                while True:
                    if self._stop_requested.is_set() and self._queue.empty():
                        break
                    wait = self.POLL_INTERVAL
                    if output is not None and self.written_records > self.synced_records:
                        wait = min(wait, max(.001, self.sync_interval_s-(time.monotonic()-self._last_sync)))
                    try:
                        row = self._queue.get(timeout=wait)
                    except queue.Empty:
                        row = None
                    if row is not None:
                        try:
                            line = json.dumps(_json_value(row), allow_nan=False, separators=(',', ':')) + '\n'
                        except Exception:
                            self.serialization_errors += 1
                            logger.exception('Flight log serialization failed for stage %s', row.get('stage'))
                            continue
                        first = output is None
                        if first:
                            output = resources.enter_context(self.path.open('x', encoding='utf-8', buffering=1))
                        output.write(line)
                        output.flush()
                        self.written_records += 1
                        self._last_write = time.monotonic()
                        stage = row['stage']
                        self._stages[stage] = self._stages.get(stage, 0) + 1
                        if first or stage == 'session_start':
                            self._sync_output(output)
                            if first:
                                self._sync_directory(self.directory)
                                logger.info('Flight diagnostics: %s (first record written and fsynced)', self.path)
                            self._status_changed.set()
                        if self._stages[stage] == 1:
                            logger.info('Flight log stage %s: first record written', stage)
                    now = time.monotonic()
                    if output is not None and self.written_records > self.synced_records and (
                            now-self._last_sync >= self.sync_interval_s
                            or (self._force_sync.is_set() and self._queue.empty())):
                        self._sync_output(output)
                    if self._queue.empty():
                        self._force_sync.clear()
                    if self._status_changed.is_set() or now-self._last_status_write >= self.STATUS_INTERVAL:
                        self._status_changed.clear()
                        self._write_status()
                if output is not None:
                    self._sync_output(output)
                self._write_status()
        except Exception as exc:
            self._failed = True
            self._storage_ready = False
            self.last_error = f'{type(exc).__name__}: {exc}'
            logger.exception('Flight logging failed; control continues without file diagnostics')
            try:
                self._write_status()
            except Exception:
                logger.error('Could not persist logger failure status: %s', self.status_path)
        finally:
            self._ready.set()

    def close(self):
        self._closed = True
        self._stop_requested.set()
        if self._thread is None or not self._thread.is_alive():
            return
        self._thread.join(timeout=5.0)
        logger.info('Flight log: written=%d synced=%d dropped=%d serialization_errors=%d failed=%s path=%s',
                    self.written_records, self.synced_records, self.dropped_records, self.serialization_errors,
                    self._failed, self.path)
        if self._thread.is_alive():
            logger.error('Flight log writer still busy; trailing diagnostics may be lost')
        if self.dropped_records:
            logger.warning('Dropped %d flight diagnostic records', self.dropped_records)

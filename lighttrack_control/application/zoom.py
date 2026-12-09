"""Turn operator Zoom events into bounded serial lens-motion requests."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
import logging
import time

from lighttrack_control.domain.validation import finite_number

logger = logging.getLogger(__name__)


class ZoomHandler:
    # Pelco-D 5.0.1 section 3.1: refresh motion about every five seconds
    # on cameras with their own runaway timeout.
    KEEPALIVE_INTERVAL_S = 4.0

    def __init__(self, camera, command_timeout_s):
        self.camera = camera
        self.command_timeout_s = command_timeout_s
        self._pending = asyncio.Queue(maxsize=1)
        self._last_event = float('-inf')
        self._direction = 0
        self._deadline = None
        self._last_sent_at = float('-inf')
        self._closed = False
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='ptz-serial')

    async def on_zoom_request(self, event):
        if self._closed or not isinstance(event.data, dict):
            return
        value = event.data.get('value')
        if (not finite_number(value) or value not in (-1, 0, 1)
                or not finite_number(event.timestamp)
                or event.timestamp <= self._last_event):
            return
        self._last_event = event.timestamp
        if self._pending.full():
            self._pending.get_nowait()
        self._pending.put_nowait((event.timestamp, int(value)))

    async def _send(self, direction):
        # Serial writes can block until write_timeout. Keep them off the event
        # loop and finish an in-flight write before sending the shutdown stop.
        write = asyncio.get_running_loop().run_in_executor(self._executor, self.camera.zoom, direction)
        try:
            await asyncio.shield(write)
        except asyncio.CancelledError:
            await write
            raise
        self._direction = direction
        self._last_sent_at = time.monotonic()
        logger.info('PTZ zoom command sent: %s', direction)

    async def run(self):
        try:
            while True:
                if self._direction:
                    now = time.monotonic()
                    remaining = self._deadline - now
                    if remaining <= 0:
                        await self._send(0)
                        continue
                    refresh_in = self._last_sent_at + self.KEEPALIVE_INTERVAL_S - now
                    if refresh_in <= 0:
                        await self._send(self._direction)
                        continue
                    try:
                        timestamp, direction = await asyncio.wait_for(
                            self._pending.get(), min(remaining, refresh_in))
                    except asyncio.TimeoutError:
                        continue
                else:
                    timestamp, direction = await self._pending.get()
                deadline = timestamp + self.command_timeout_s
                # A queued start must never restart motion after it has expired.
                if direction and time.monotonic() >= deadline:
                    continue
                if direction != self._direction or direction == 0:
                    await self._send(direction)
                self._deadline = deadline
        except (OSError, RuntimeError):
            # A disconnected optional lens controller must not terminate the
            # flight application or trigger an autopilot mode change.
            self._closed = True
            logger.exception('PTZ zoom disabled after serial failure; restart to reconnect')
            await self._stop_camera()
            await asyncio.Event().wait()
        finally:
            self._closed = True
            try:
                await self._stop_camera()
            finally:
                self._executor.shutdown(wait=True)

    async def _stop_camera(self):
        try:
            await self._send(0)
        except (OSError, RuntimeError):
            logger.exception('Failed to send PTZ zoom stop')


def build_zoom_handler(config, resources):
    """Select camera support without coupling UDP to a particular protocol."""
    if config.type == 'none':
        logger.info('PTZ camera control disabled')
        return None
    if config.type != 'analog_zoom':
        raise ValueError(f'Unknown PTZ camera type: {config.type}')
    from lighttrack_control.infrastructure.ptz.analog_zoom import AnalogZoomCamera

    camera = AnalogZoomCamera(config)
    resources.callback(camera.close)
    camera.open()
    return ZoomHandler(camera, config.command_timeout_s)

"""Async event dispatch; preserves the original concurrent subscriber model."""

import asyncio
import logging
from collections import defaultdict

logger = logging.getLogger(__name__)


class EventBus:
    def __init__(self):
        self.subscribers = defaultdict(list)
        self._tasks = set()
        self._closed = False

    def subscribe(self, event_type, callback):
        if self._closed:
            raise RuntimeError("Event bus is closed")
        if callback not in self.subscribers[event_type]:
            self.subscribers[event_type].append(callback)

    async def publish(self, event_type, event):
        if self._closed:
            return
        for callback in tuple(self.subscribers.get(event_type, ())):
            task = asyncio.create_task(callback(event), name=f"event:{event_type}")
            self._tasks.add(task)
            task.add_done_callback(self._completed)
        if self.subscribers.get(event_type):
            await asyncio.sleep(0)

    def _completed(self, task):
        self._tasks.discard(task)
        if not task.cancelled():
            exc = task.exception()
            if exc is not None:
                logger.error("Subscriber failed: %s", task.get_name(),
                             exc_info=(type(exc), exc, exc.__traceback__))

    async def close(self):
        self._closed = True
        tasks = tuple(self._tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._tasks.clear()

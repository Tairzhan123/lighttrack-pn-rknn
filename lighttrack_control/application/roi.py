"""Translate operator ROI messages into tracking requests."""

import time
import math

from lighttrack_control.domain.events import Event
from lighttrack_control.domain.geometry import adjust_bbox_to_16_9


class RoiHandler:
    def __init__(self, bus, width, height):
        self.bus = bus
        self.width = width
        self.height = height

    async def on_update(self, event):
        data = event.data
        try:
            values = [float(data[key]) for key in (
                "squareX", "squareY", "squareWidth", "squareHeight",
                "windowWidth", "windowHeight",
            )]
            if not all(math.isfinite(value) for value in values):
                return
            x, y, width, height, canvas_width, canvas_height = map(int, values)
        except (TypeError, KeyError, ValueError, OverflowError):
            return
        if width > 0 and height > 0:
            if canvas_width <= 0 or canvas_height <= 0:
                return
            roi = adjust_bbox_to_16_9(
                [x, y, width, height], canvas_width, canvas_height,
                self.width, self.height,
            )
            await self.bus.publish("tracking_start", Event(time.monotonic(), roi))
        else:
            await self.bus.publish("tracking_stop", Event(time.monotonic(), None))

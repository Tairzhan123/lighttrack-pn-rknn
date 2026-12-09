from lighttrack_control.domain.events import Event


class StreamManager:
    """Routes raw frames either to the tracker or directly to the video streamer."""

    def __init__(self, streamer, bus):
        self.streamer = streamer
        self.tracking_active = False
        self.roi = None
        self.bus = bus

    async def on_tracking_start(self, event):
        self.roi = event.data
        self.tracking_active = True

    async def on_tracking_stop(self, event):
        self.tracking_active = False
        self.roi = None

    async def on_frame_received(self, event):
        if self.tracking_active:
            # Capture already yields an owned array per frame and detector is paused.
            await self.bus.publish("frame_2_track", Event(event.timestamp, event.data, dict(event.metadata)))
        else:
            self.streamer.push_to_pipeline(event.data, timestamp=event.timestamp, tracking=False)

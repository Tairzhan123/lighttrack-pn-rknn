"""YOLO object detection manager using hardened RKNN pool (zero OpenCV)."""

import asyncio
from functools import partial
import logging
import time

from lighttrack_control.algorithms.tracking.centroid_tracker import CentroidTracker
from lighttrack_control.domain.events import Event
from lighttrack_control.infrastructure.inference.rknn_pool import rknnPoolExecutor
from lighttrack_control.infrastructure.inference.yolo_detector import IMG_SIZE, detect_objects
from lighttrack_control.infrastructure.udp import send_json_to_server

logger = logging.getLogger(__name__)


def _resize_640(frame, image_ops):
    if image_ops is not None:
        return image_ops.resize(frame, (IMG_SIZE, IMG_SIZE))
    import numpy as np
    from PIL import Image

    arr = np.asarray(frame)
    if arr.shape[:2] == (IMG_SIZE, IMG_SIZE):
        return arr
    return np.asarray(Image.fromarray(arr).resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)).copy()


class NnDetectorManager:
    def __init__(
        self,
        bus,
        model_path,
        server_addr,
        server_port,
        *,
        image_ops=None,
        width=1280,
        height=720,
        tpes=3,
        core_masks=None,
    ):
        self.image_ops = image_ops
        self.bus = bus
        self.model_path = model_path
        self.server_addr = server_addr
        self.server_port = server_port
        self.output_size = (int(width), int(height))

        self.is_paused = False
        self.tpes = int(tpes)
        self.core_masks = tuple(core_masks) if core_masks else None
        self.pool = None
        self._pool_lock = asyncio.Lock()
        self.centroid_tracker = CentroidTracker(maxDisappeared=50)
        self.frame_queue = asyncio.Queue(maxsize=1)
        self._init_pool()

    def _init_pool(self):
        if self.pool is None:
            logger.info("Initializing NN Pool (%d workers, masks=%s)...", self.tpes, self.core_masks)
            self.pool = rknnPoolExecutor(
                rknnModel=self.model_path,
                TPEs=self.tpes,
                core_masks=self.core_masks,
                func=partial(
                    detect_objects,
                    tracker=self.centroid_tracker,
                    image_ops=self.image_ops,
                    output_size=self.output_size,
                ),
            )

    async def on_tracking_start(self, event):
        """Pause NN when LightTrack is active to free NPU resources."""
        self.is_paused = True
        async with self._pool_lock:
            if self.pool:
                logger.info("Releasing NN Pool...")
                self.pool.release()
                self.pool = None
        while not self.frame_queue.empty():
            self.frame_queue.get_nowait()

    async def on_tracking_stop(self, event):
        """Resume NN when LightTrack stops."""
        async with self._pool_lock:
            self._init_pool()
            self.is_paused = False

    async def on_frame_received(self, event):
        if self.is_paused or self.pool is None:
            return
        frame = _resize_640(event.data, self.image_ops)
        if self.frame_queue.full():
            try:
                self.frame_queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            self.frame_queue.put_nowait(frame)
        except asyncio.QueueFull:
            pass

    def _run_inference_sync(self, frame):
        if self.pool is None:
            return None, False
        self.pool.put(frame)
        return self.pool.get()

    async def run_worker(self):
        await self.bus.publish("nn_initialized", Event(time.monotonic(), True))
        loop = asyncio.get_running_loop()
        while True:
            if self.is_paused:
                await asyncio.sleep(0.1)
                continue
            frame = await self.frame_queue.get()
            try:
                async with self._pool_lock:
                    if self.is_paused:
                        continue
                    inference = loop.run_in_executor(None, self._run_inference_sync, frame)
                    try:
                        result_json, flag = await asyncio.shield(inference)
                    except asyncio.CancelledError as cancelled:
                        try:
                            await inference
                        finally:
                            raise cancelled
                if flag and result_json:
                    send_json_to_server(result_json, self.server_addr, self.server_port)
                    await self.bus.publish("nn_detections", Event(time.time(), result_json))
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("NN Worker error: %s", exc)

    def close(self):
        if self.pool is not None:
            self.pool.release()
            self.pool = None

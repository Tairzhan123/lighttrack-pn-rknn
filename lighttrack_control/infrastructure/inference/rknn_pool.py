"""Thread-safe RKNN worker pool with configurable NPU core masks (RK3588 & RK3576)."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager
import logging
from queue import Empty, Queue
import threading

from lighttrack_control.infrastructure.inference.rknn_runtime import RknnModel

logger = logging.getLogger(__name__)

_CORE_BY_SLOT = {
    0: "NPU_CORE_0",
    1: "NPU_CORE_1",
    2: "NPU_CORE_2",
    -1: "NPU_CORE_0_1_2",
}


def initRKNN(rknnModel="./rknnModel/yolov5s.rknn", id=0, *, core_mask=None, runtime_factory=None):
    """Initialize one RKNN model pinned to a core mask; raises on error."""
    resolved = core_mask if core_mask is not None else _CORE_BY_SLOT.get(id)
    return RknnModel(rknnModel, core_mask=resolved, runtime_factory=runtime_factory)


def initRKNNs(
    rknnModel="./rknnModel/yolov5s.rknn",
    TPEs=1,
    *,
    core_masks=None,
    runtime_factory=None,
):
    """Initialize ``TPEs`` RKNN models across ``core_masks``, rolling back on failure."""
    if TPEs <= 0:
        raise ValueError("TPEs must be a positive integer")
    masks = tuple(core_masks) if core_masks else ("NPU_CORE_0", "NPU_CORE_1", "NPU_CORE_2")
    models = []
    try:
        for index in range(TPEs):
            mask = masks[index % len(masks)]
            models.append(initRKNN(rknnModel, core_mask=mask, runtime_factory=runtime_factory))
    except Exception:
        for model in models:
            try:
                model.release()
            except Exception:
                logger.debug("Ignoring RKNN release error during pool rollback", exc_info=True)
        raise
    return models


class rknnPoolExecutor(AbstractContextManager):
    """Bounded concurrent RKNN executor with safe shutdown and resource cleanup."""

    def __init__(self, rknnModel, TPEs, func, *, core_masks=None, runtime_factory=None):
        if TPEs <= 0:
            raise ValueError("TPEs must be a positive integer")
        self.TPEs = int(TPEs)
        self.func = func
        self.queue = Queue()
        self.lock = threading.Lock()
        self._closed = False
        self.num = 0
        self.box_glob = None
        self.scores_glob = None
        self.rknnPool = initRKNNs(
            rknnModel,
            self.TPEs,
            core_masks=core_masks,
            runtime_factory=runtime_factory,
        )
        self.pool = ThreadPoolExecutor(max_workers=self.TPEs, thread_name_prefix="rknn-pool")

    def put(self, frame):
        with self.lock:
            if self._closed:
                raise RuntimeError("RKNN pool has been released")
            model = self.rknnPool[self.num % self.TPEs]
            self.num += 1
            future = self.pool.submit(self.func, model, frame)
            self.queue.put(future)
            return future

    def get(self, timeout=None):
        try:
            future = self.queue.get_nowait() if timeout is None else self.queue.get(timeout=timeout)
        except Empty:
            return None, False
        return future.result(), True

    def release(self):
        with self.lock:
            if self._closed:
                return
            self._closed = True
        self.pool.shutdown(wait=True)
        while True:
            try:
                self.queue.get_nowait()
            except Empty:
                break
        for model in self.rknnPool:
            try:
                model.release()
            except Exception:
                logger.warning("Failed to release RKNN pool worker", exc_info=True)
        self.rknnPool.clear()

    def close(self):
        self.release()

    def __exit__(self, exc_type, exc, traceback):
        self.release()
        return False

    def update_globals(self, boxes, scores):
        with self.lock:
            self.box_glob = boxes
            self.scores_glob = scores

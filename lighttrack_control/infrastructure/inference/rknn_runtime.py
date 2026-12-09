"""Safe RKNNLite model wrapper with strict output validation and idempotent release."""

from contextlib import AbstractContextManager
import logging
from pathlib import Path
import threading

logger = logging.getLogger(__name__)


def _resolve_core_mask(rknn_cls, core_mask):
    if core_mask is None or isinstance(core_mask, int):
        return core_mask
    name = str(core_mask).strip().upper()
    mapping = {
        "AUTO": None,
        "0": getattr(rknn_cls, "NPU_CORE_0", None),
        "1": getattr(rknn_cls, "NPU_CORE_1", None),
        "2": getattr(rknn_cls, "NPU_CORE_2", None),
        "0_1": getattr(rknn_cls, "NPU_CORE_0_1", None),
        "0_1_2": getattr(rknn_cls, "NPU_CORE_0_1_2", None),
        "NPU_CORE_0": getattr(rknn_cls, "NPU_CORE_0", None),
        "NPU_CORE_1": getattr(rknn_cls, "NPU_CORE_1", None),
        "NPU_CORE_2": getattr(rknn_cls, "NPU_CORE_2", None),
        "NPU_CORE_0_1": getattr(rknn_cls, "NPU_CORE_0_1", None),
        "NPU_CORE_0_1_2": getattr(rknn_cls, "NPU_CORE_0_1_2", None),
    }
    if name not in mapping:
        raise ValueError(f"Unsupported RKNN core mask: {core_mask!r}")
    return mapping[name]


def _check_finite_sequence(item):
    import math

    if isinstance(item, (list, tuple)):
        if not item:
            return 0, True
        total = 0
        for sub in item:
            count, ok = _check_finite_sequence(sub)
            total += count
            if not ok:
                return total, False
        return total, True
    if isinstance(item, bool) or not isinstance(item, (int, float)):
        return 1, False
    return 1, math.isfinite(item)


def validate_rknn_outputs(outputs, *, expected_count=None, expected_sizes=None, model_name="RKNN"):
    """Ensure RKNN inference returned non-empty, finite tensors of expected structure."""
    if not outputs or not isinstance(outputs, (list, tuple)):
        raise RuntimeError(f"{model_name} inference returned no outputs")
    if expected_count is not None and len(outputs) < expected_count:
        raise RuntimeError(
            f"{model_name} inference returned {len(outputs)} tensors, expected at least {expected_count}"
        )
    try:
        import numpy as np
    except ImportError:
        np = None

    checked = []
    for index, tensor in enumerate(outputs):
        if np is not None:
            array = np.asarray(tensor)
            size = array.size
            finite = bool(size > 0 and np.isfinite(array).all())
            checked_item = array
        else:
            size, finite = _check_finite_sequence(tensor)
            checked_item = tensor
        if size == 0:
            raise RuntimeError(f"{model_name} output[{index}] is empty")
        if expected_sizes is not None and index < len(expected_sizes):
            expected_size = expected_sizes[index]
            if expected_size is not None and size != expected_size:
                raise RuntimeError(
                    f"{model_name} output[{index}] size {size} != expected {expected_size}"
                )
        if not finite:
            raise RuntimeError(f"{model_name} output[{index}] contains non-finite values")
        checked.append(checked_item)
    return checked


class RknnModel(AbstractContextManager):
    """Owns one RKNNLite runtime instance without ever calling sys.exit()."""

    def __init__(self, model_path, *, core_mask=None, runtime_factory=None, name=None):
        self.model_path = str(model_path)
        self.name = name or Path(self.model_path).name
        self._lock = threading.Lock()
        self._closed = False
        self._runtime = None

        if runtime_factory is None:
            from rknnlite.api import RKNNLite

            runtime_cls = RKNNLite
            runtime = RKNNLite()
        else:
            runtime = runtime_factory()
            runtime_cls = type(runtime)

        try:
            ret = runtime.load_rknn(self.model_path)
            if ret != 0:
                raise RuntimeError(f"Failed to load RKNN model {self.model_path} (code={ret})")
            resolved_mask = _resolve_core_mask(runtime_cls, core_mask)
            if resolved_mask is not None:
                ret = runtime.init_runtime(core_mask=resolved_mask)
            else:
                ret = runtime.init_runtime()
            if ret != 0:
                raise RuntimeError(
                    f"Failed to initialize RKNN runtime for {self.model_path} (code={ret})"
                )
        except Exception:
            try:
                runtime.release()
            except Exception:
                logger.debug("Ignoring RKNN release error after failed startup", exc_info=True)
            raise

        self._runtime = runtime
        logger.info("RKNN model ready: %s (core_mask=%s)", self.model_path, core_mask)

    @property
    def closed(self):
        return self._closed

    def inference(self, inputs, *, expected_count=None, expected_sizes=None, **kwargs):
        with self._lock:
            if self._closed or self._runtime is None:
                raise RuntimeError(f"RKNN model {self.name} has already been released")
            outputs = self._runtime.inference(inputs=inputs, **kwargs)
        return validate_rknn_outputs(
            outputs,
            expected_count=expected_count,
            expected_sizes=expected_sizes,
            model_name=self.name,
        )

    def release(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            runtime = self._runtime
            self._runtime = None
        if runtime is not None:
            runtime.release()

    def close(self):
        self.release()

    def __exit__(self, exc_type, exc, traceback):
        self.release()
        return False

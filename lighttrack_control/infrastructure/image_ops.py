"""Selectable image operations (Rockchip RGA + pure NumPy/Pillow CPU fallback, no OpenCV)."""

from collections import Counter
import logging
import threading

logger = logging.getLogger(__name__)


def _pillow_resampling(interpolation):
    from PIL import Image

    if interpolation is None or interpolation in ("linear", "bilinear", 1):
        return Image.Resampling.BILINEAR
    if interpolation in ("nearest", 0):
        return Image.Resampling.NEAREST
    if interpolation in ("cubic", "bicubic", 2):
        return Image.Resampling.BICUBIC
    if interpolation in ("area", "box", 3):
        return Image.Resampling.BOX
    if interpolation in ("lanczos", 4):
        return Image.Resampling.LANCZOS
    return Image.Resampling.BILINEAR


def _numpy_bgr_to_nv12(image, color_space="bt601_limited"):
    """Vectorized pure-NumPy BGR888 -> NV12 conversion (even width and height)."""
    import numpy as np

    h, w = image.shape[:2]
    if w % 2 or h % 2:
        raise ValueError("NV12 requires even width and height")
    arr = np.asarray(image, dtype=np.float32)
    b = arr[:, :, 0]
    g = arr[:, :, 1]
    r = arr[:, :, 2]

    if color_space == "bt709_limited":
        y = 16.0 + (0.182586 * r + 0.614231 * g + 0.062007 * b)
        u_full = 128.0 + (-0.100644 * r - 0.338572 * g + 0.439216 * b)
        v_full = 128.0 + (0.439216 * r - 0.398942 * g - 0.040274 * b)
    elif color_space == "bt601_full":
        y = 0.299 * r + 0.587 * g + 0.114 * b
        u_full = 128.0 + (-0.168736 * r - 0.331264 * g + 0.5 * b)
        v_full = 128.0 + (0.5 * r - 0.418688 * g - 0.081312 * b)
    else:  # bt601_limited
        y = 16.0 + (0.256788 * r + 0.504129 * g + 0.097906 * b)
        u_full = 128.0 + (-0.148223 * r - 0.290993 * g + 0.439216 * b)
        v_full = 128.0 + (0.439216 * r - 0.367788 * g - 0.071427 * b)

    y_plane = np.clip(np.rint(y), 0, 255).astype(np.uint8)
    u_sub = u_full.reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))
    v_sub = v_full.reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))
    uv_plane = np.empty((h // 2, w), dtype=np.uint8)
    uv_plane[:, 0::2] = np.clip(np.rint(u_sub), 0, 255).astype(np.uint8)
    uv_plane[:, 1::2] = np.clip(np.rint(v_sub), 0, 255).astype(np.uint8)
    return np.vstack((y_plane, uv_plane))


class ImageOperations:
    """Hardware-first image operations with counted NumPy/Pillow fallbacks (zero OpenCV)."""

    def __init__(self, config):
        self.backend = config.backend
        self.config = config
        self.engine = None
        self._counts = Counter()
        self._lock = threading.Lock()
        self._warned = set()
        if self.backend == "rga":
            from lighttrack_control.infrastructure.rga import RgaEngine

            self.engine = RgaEngine(config.rga_library, config.color_space)
            logger.info("Image backend: RGA (%s); %s", config.rga_library, self.engine.info())
        else:
            logger.info("Image backend: CPU (Pillow/NumPy, no OpenCV)")

    def _count(self, key):
        with self._lock:
            self._counts[key] += 1

    def diagnostics(self):
        with self._lock:
            return dict(backend=self.backend, operations=dict(self._counts))

    def _perform(self, operation, accelerated, cpu):
        if self.engine is not None:
            try:
                result = accelerated()
                self._count("rga_" + operation)
                return result
            except (RuntimeError, ValueError) as exc:
                if not self.config.allow_cpu_fallback:
                    raise
                with self._lock:
                    warn = operation not in self._warned
                    self._warned.add(operation)
                if warn:
                    logger.warning(
                        "RGA %s unavailable; using CPU (Pillow/NumPy) fallback: %s",
                        operation,
                        exc,
                    )
                self._count("cpu_fallback_" + operation)
        else:
            self._count("cpu_" + operation)
        return cpu()

    def resize(self, image, size, interpolation=None, *, copy=False):
        import numpy as np

        arr = np.asarray(image)
        target_w, target_h = int(size[0]), int(size[1])
        if arr.ndim >= 2 and arr.shape[:2] == (target_h, target_w):
            self._count("resize_skipped")
            return arr.copy() if copy else arr

        def cpu():
            from PIL import Image

            resampling = _pillow_resampling(interpolation)
            pil_image = Image.fromarray(arr)
            resized = pil_image.resize((target_w, target_h), resampling)
            return np.asarray(resized).copy()

        def accelerated():
            return self.engine.transform(arr, (target_w, target_h))

        if self.engine is not None and interpolation not in (None, "linear", "bilinear", 1):
            self._count("cpu_interpolation_resize")
            return cpu()
        return self._perform("resize", accelerated, cpu)

    def convert(self, image, conversion):
        import numpy as np

        if conversion not in ("BGR2RGB", "RGB2BGR"):
            raise ValueError(f"Unsupported image backend color operation: {conversion}")
        arr = np.asarray(image)

        def cpu():
            return np.ascontiguousarray(arr[..., ::-1])

        return self._perform(
            "color",
            lambda: self.engine.transform(
                arr,
                (arr.shape[1], arr.shape[0]),
                source_format=conversion[:3],
                dest_format=conversion[4:],
            ),
            cpu,
        )

    def nv12(self, image):
        """Convert BGR888 HxWx3 uint8 to packed NV12 for hardware encoders."""
        import numpy as np

        arr = np.asarray(image)
        h, w = arr.shape[:2]
        if w % 4 or h % 2:
            raise ValueError("NV12 streaming requires width divisible by 4 and even height")

        def cpu():
            return _numpy_bgr_to_nv12(arr, color_space=self.config.color_space)

        return self._perform(
            "nv12",
            lambda: self.engine.transform(arr, (w, h), dest_format="NV12"),
            cpu,
        )

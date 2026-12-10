import numpy as np
import onnxruntime as ort


class LightGlueRunner:
    def __init__(
        self,
        lightglue_path: str,
        extractor_path=None,
        providers=None,
    ):
        if providers is None:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        # Extractor is the SuperPoint_Encoder ONNX model (returns scores, descriptors)
        self.extractor = (
            ort.InferenceSession(
                extractor_path,
                providers=providers,
            )
            if extractor_path is not None
            else None
        )
        sess_options = ort.SessionOptions()
        self.lightglue = ort.InferenceSession(
            lightglue_path, sess_options=sess_options, providers=providers
        )

        self.active_provider = self.lightglue.get_providers()[0]
        
    def get_active_provider(self):
        return self.active_provider

    def run_extractor(self, image: np.ndarray):
        """
        Запускает SuperPoint_Encoder ONNX модель.
        Args:
            image: входное изображение [1, 1, H, W]
        Returns:
            scores: карта оценок [1, H, W]
            descriptors: карта дескрипторов [1, 256, H/8, W/8]
        """
        if self.extractor is None:
            raise ValueError("Extractor model path was not provided.")
            
        scores, descriptors = self.extractor.run(None, {"image": image})
        return scores, descriptors

    def run_for_rknn_prepare(
        self,
        kpts0: np.ndarray,
        kpts1: np.ndarray,
        desc0: np.ndarray,
        desc1: np.ndarray,
        image_size=(640, 640),
    ):
        """
        Подготовка данных для LightGlue - возвращает сырые scores для постобработки
        Args:
            kpts0: ключевые точки первого изображения [1, N, 2]
            kpts1: ключевые точки второго изображения [1, M, 2]
            desc0: дескрипторы первого изображения [1, N, 256]
            desc1: дескрипторы второго изображения [1, M, 256]
            image_size: (height, width) входных изображений
        Returns:
            scores: матрица оценок совпадений [1, N, M]
        """

        # Конвертируем все входы в float32
        kpts0 = kpts0.astype(np.float32) if kpts0.dtype != np.float32 else kpts0
        kpts1 = kpts1.astype(np.float32) if kpts1.dtype != np.float32 else kpts1
        desc0 = desc0.astype(np.float32) if desc0.dtype != np.float32 else desc0
        desc1 = desc1.astype(np.float32) if desc1.dtype != np.float32 else desc1

        # Нормализуем ключевые точки
        kpts0_norm = self.normalize_keypoints_for_lightglue(kpts0, image_size=image_size)
        kpts1_norm = self.normalize_keypoints_for_lightglue(kpts1, image_size=image_size)

        # Запускаем LightGlue и получаем сырые scores
        outputs = self.lightglue.run(
            None,
            {
                "kpts0": kpts0_norm,
                "kpts1": kpts1_norm,
                "desc0": desc0,
                "desc1": desc1,
            },
        )

        scores = outputs[0]
        return scores

    def normalize_keypoints_for_lightglue(self, kpts: np.ndarray, image_size=(640, 640)) -> np.ndarray:
        """
        Нормализация ключевых точек для LightGlue
        Args:
            kpts: ключевые точки [1, N, 2]
            image_size: (height, width)
        Returns:
            нормализованные ключевые точки [1, N, 2]
        """
        h, w = image_size

        size = np.array([w, h], dtype=np.float32)
        shift = size / 2
        scale = size.max() / 2

        # Нормализуем
        kpts_normalized = (kpts - shift) / scale
        return kpts_normalized.astype(np.float32)

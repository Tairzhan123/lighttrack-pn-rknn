import numpy as np
from typing import Tuple, Optional
import cv2

#NMS (Numpy/OpenCV equivalent of simple_nms from superpoint.py) 
def simple_nms_numpy(scores: np.ndarray, nms_radius: int) -> np.ndarray:
    """Fast Non-maximum suppression to remove nearby points (numpy version)"""
    assert nms_radius >= 0

    if nms_radius == 0:
        return scores.copy()

    kernel_size = nms_radius * 2 + 1
    kernel = np.ones((kernel_size, kernel_size), dtype=np.float32)
    
    # Max pooling с помощью morphology (cv2.dilate - это max pool для бинарных/grayscale изображений)
    max_scores = cv2.dilate(scores, kernel)
    
    # Точки которые являются максимумами в своем окрестности
    is_maxima = (scores == max_scores) & (scores > 0)
    
    # Дополнительная проверка как в оригинальном SuperPoint (2 итерации)
    for _ in range(2):
        # supp_mask = max_pool(max_mask.float()) > 0
        supp_mask = cv2.dilate(is_maxima.astype(np.float32), kernel) > 0
        
        # supp_scores = torch.where(supp_mask, zeros, scores)
        supp_scores = np.where(supp_mask, 0, scores)
        
        # new_max_mask = (supp_scores == max_pool(supp_scores)) & (supp_scores > 0)
        new_max_scores = cv2.dilate(supp_scores, kernel)
        new_is_maxima = (supp_scores == new_max_scores) & (supp_scores > 0)
        
        # max_mask = max_mask | (new_max_mask & (~supp_mask))
        is_maxima = is_maxima | (new_is_maxima & (~supp_mask))
    
    return np.where(is_maxima, scores, 0)

def custom_l2_normalize_numpy(x: np.ndarray, axis: int = 1, eps: float = 1e-8) -> np.ndarray:
    """
    NumPy version of custom L2 normalization.
    Equivalent to: x / sqrt(sum(x^2) + eps)
    
    Args:
        x: Input array
        axis: Axis along which to normalize
        eps: Small constant for numerical stability
    
    Returns:
        L2-normalized array
    """
    # 1. x^2
    x_sq = np.square(x)
    
    # 2. sum(x^2) along axis
    sum_sq = np.sum(x_sq, axis=axis, keepdims=True)
    
    # 3. sqrt(sum(x^2))
    norm = np.sqrt(sum_sq)
    
    # 4. Add epsilon for stability
    norm = norm + eps
    
    # 5. x / norm
    return x / norm

#Билинейная интерполяция, имитирующая grid_sample (для дескрипторов) 
def bilinear_interpolate_numpy_grid_sample(descriptors: np.ndarray, keypoints: np.ndarray, 
                                           H: int, W: int) -> np.ndarray:
    """
    Bilinear interpolation for descriptors (numpy version)
    Имитирует torch.nn.functional.grid_sample с align_corners=True
    keypoints: [N, 2] in (x, y) format, normalized to [-1, 1]
    descriptors: [1, 256, H, W]
    """
    
    # 1. Денормализация из [-1, 1] в пиксельные координаты [0, W-1]
    x = ((keypoints[:, 0] + 1) / 2) * (W - 1)
    y = ((keypoints[:, 1] + 1) / 2) * (H - 1)
    
    # 2. Находим 4 ближайших пикселя
    x0 = np.floor(x).astype(int)
    x1 = x0 + 1
    y0 = np.floor(y).astype(int)
    y1 = y0 + 1
    
    # 3. Clip to image boundaries
    x0 = np.clip(x0, 0, W-1)
    x1 = np.clip(x1, 0, W-1)
    y0 = np.clip(y0, 0, H-1)
    y1 = np.clip(y1, 0, H-1)
    
    # 4. Вычисляем веса (интерполяционные коэффициенты)
    dx = x - x0
    dy = y - y0
    
    wa = (1 - dx) * (1 - dy)  # (x0, y0)
    wb = dx * (1 - dy)        # (x1, y0)
    wc = (1 - dx) * dy        # (x0, y1)
    wd = dx * dy              # (x1, y1)
    
    # 5. Get descriptor values at corners
    desc = descriptors[0]  # [256, H, W]
    Ia = desc[:, y0, x0]   # [256, N]
    Ib = desc[:, y0, x1]   # [256, N]
    Ic = desc[:, y1, x0]   # [256, N]
    Id = desc[:, y1, x1]   # [256, N]
    
    # 6. Interpolate
    interpolated = (Ia * wa + Ib * wb + Ic * wc + Id * wd)  # [256, N]
    
    # 7. L2 normalize - УДАЛЕНО! Будет сделано позже
    # norms = np.linalg.norm(interpolated, axis=0, keepdims=True)
    # norms = np.maximum(norms, 1e-8)
    # interpolated = interpolated / norms
    
    return interpolated  # [256, N] - ЕЩЕ НЕ НОРМАЛИЗОВАНЫ

#Выборка дескрипторов (Имитация sample_descriptors из superpoint.py)
def sample_descriptors_numpy(keypoints: np.ndarray, descriptors: np.ndarray) -> np.ndarray:
    """
    Interpolate descriptors at keypoint locations (numpy version)
    Имитирует логику sample_descriptors из superpoint.py
    
    Args:
        keypoints: [1, N, 2] - координаты в пространстве 0-640
        descriptors: [1, 256, H_desc, W_desc] - карта дескрипторов (80x80)
    
    Returns:
        sampled_descriptors: [1, N, 256] - ЕЩЕ НЕ НОРМАЛИЗОВАНЫ
    """
    b, c, h, w = descriptors.shape
    keypoints = keypoints[0]  # [N, 2] - координаты в пространстве 0-640
    s = 8 # Масштаб уменьшения
    
    # Проверка на пустые ключевые точки
    if keypoints.shape[0] == 0:
        return np.zeros((1, 0, 256), dtype=np.float32)
    
    # Раздельные масштабные коэффициенты для X и Y (работает и для неквадратных карт)
    scale_x = w * s - s / 2 - 0.5
    scale_y = h * s - s / 2 - 0.5
    scale_factor = np.array([scale_x, scale_y], dtype=np.float32)

    # Сдвиг
    keypoints_shifted = keypoints - s / 2 + 0.5

    # Нормализация к [0, 1]
    keypoints_norm_0_1 = keypoints_shifted / scale_factor
    
    # Нормализация к [-1, 1] для grid_sample
    keypoints_norm_m1_1 = keypoints_norm_0_1 * 2 - 1
    
    # Sample descriptors using bilinear interpolation
    sampled_descriptors = bilinear_interpolate_numpy_grid_sample(
        descriptors, keypoints_norm_m1_1, h, w
    )  # [256, N] - НЕ НОРМАЛИЗОВАНЫ
    
    return sampled_descriptors.transpose(1, 0)[np.newaxis]  # [1, N, 256] - НЕ НОРМАЛИЗОВАНЫ

#SuperPoint PostProcessor
class SuperPoint_PostProcessor:
    """
    Pure numpy CPU-based post-processor for SuperPoint.
    
    АДАПТИРОВАНО под:
    - scores: [1, H_in, W_in] (например, 640x640)
    - descriptors: [1, 256, H_in/8, W_in/8] (например, 80x80)
    """
    def __init__(self, conf: dict):
        self.conf = conf
        self.nms_radius = conf.get("nms_radius", 4)
        self.max_num_keypoints = conf.get("max_num_keypoints", 800)
        self.remove_borders = conf.get("remove_borders", 4)
        
        if self.max_num_keypoints is not None and self.max_num_keypoints <= 0:
            raise ValueError('"max_num_keypoints" must be positive or None')

    def __call__(self, scores: np.ndarray, descriptors: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Args:
            scores: (1, H_in, W_in) dense score map (e.g., 640x640)
            descriptors: (1, 256, H_in/8, W_in/8) dense descriptor map (e.g., 80x80)
                ВНИМАНИЕ: Теперь дескрипторы НЕ содержат L2-нормализацию!
        Returns:
            keypoints: (1, 800, 2) в координатах исходного изображения (0-640)
            scores: (1, 800)
            descriptors: (1, 800, 256) - С L2-нормализацией!
        """
        scores = np.ascontiguousarray(scores, dtype=np.float32)
        descriptors = np.ascontiguousarray(descriptors, dtype=np.float32)
        
        assert scores.shape[0] == 1 and descriptors.shape[0] == 1
        
        H_score, W_score = scores.shape[1:]
        H_desc, W_desc = descriptors.shape[2:]
        
        # 1. L2-нормализация карты дескрипторов (по канальному измерению)
        # Оригинальный SuperPoint нормализует дескрипторы до интерполяции
        descriptors_normalized = custom_l2_normalize_numpy(descriptors, axis=1, eps=1e-8)
        
        # 2. NMS на карте скора (640x640)
        scores_nms = simple_nms_numpy(scores[0], self.nms_radius)  # [H_score, W_score]
        scores_nms = scores_nms[np.newaxis]  # [1, H_score, W_score]

        # 3. Удаление ключевых точек у границ
        if self.remove_borders > 0:
            pad = self.remove_borders
            scores_nms[:, :pad] = 0
            scores_nms[:, :, :pad] = 0
            scores_nms[:, -pad:] = 0
            scores_nms[:, :, -pad:] = 0

        # 4. Извлечение ключевых точек
        y_coords, x_coords = np.where(scores_nms[0] > 0)
        point_scores = scores_nms[0, y_coords, x_coords]
        
        N = len(point_scores)
        
        # 5. Top-K Selection
        target_num = self.max_num_keypoints
        num_real = N if target_num is None else min(N, target_num)
        num_to_pad = 0 if target_num is None else max(0, target_num - N)

        if num_real == 0:
            real_kpts_x = np.zeros((0,), dtype=np.float32)
            real_kpts_y = np.zeros((0,), dtype=np.float32)
            real_scores = np.zeros((0,), dtype=np.float32)
        else:
            sorted_indices = np.argsort(point_scores)[::-1]
            topk_indices = sorted_indices[:num_real]
            real_kpts_x = x_coords[topk_indices].astype(np.float32)
            real_kpts_y = y_coords[topk_indices].astype(np.float32)
            real_scores = point_scores[topk_indices].astype(np.float32)

        # 6-7. Извлекаем дескрипторы только для реальных точек (без дублирования при паддинге)
        real_kpts = np.stack([real_kpts_x, real_kpts_y], axis=1)[np.newaxis, :, :]  # [1, num_real, 2]
        real_desc = sample_descriptors_numpy(real_kpts, descriptors_normalized)
        if num_real > 0:
            real_desc = custom_l2_normalize_numpy(real_desc, axis=2, eps=1e-8)

        if num_to_pad > 0:
            pad_kpts = np.zeros((1, num_to_pad, 2), dtype=np.float32)
            pad_scores = np.zeros((num_to_pad,), dtype=np.float32)
            pad_desc = np.zeros((1, num_to_pad, descriptors.shape[1]), dtype=np.float32)

            keypoints_scaled = np.concatenate([real_kpts, pad_kpts], axis=1)
            scores_out = np.concatenate([real_scores, pad_scores], axis=0)[np.newaxis, :]
            descriptors_out = np.concatenate([real_desc, pad_desc], axis=1)
        else:
            keypoints_scaled = real_kpts
            scores_out = real_scores[np.newaxis, :]
            descriptors_out = real_desc

        expected_n = num_real if target_num is None else target_num
        assert keypoints_scaled.shape[1] == expected_n
        assert scores_out.shape[1] == expected_n
        assert descriptors_out.shape[1] == expected_n

        return keypoints_scaled, scores_out, descriptors_out
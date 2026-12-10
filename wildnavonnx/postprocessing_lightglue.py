# postprocess.py
import numpy as np

def filter_matches_numpy(scores: np.ndarray, threshold: float = 0.5, max_matches: int = 1000):
    """
    Постобработка на CPU с использованием только numpy
    Args:
        scores: [1, M, N] или [M, N] матрица оценок совпадений
        threshold: порог уверенности
        max_matches: максимальное количество совпадений
    Returns:
        matches: [K, 2] индексы совпадений
        mscores: [K] уверенность для каждого совпадения
    """
    if scores.ndim == 3:
        scores = scores[0]  # [1, M, N] -> [M, N]
    
    M, N = scores.shape
    
    # 1. Находим взаимно лучшие совпадения
    # max по строкам (для каждого ключевой точки в img0 находим лучшую в img1)
    max0_indices = np.argmax(scores, axis=1)  # [M]
    max0_values = np.max(scores, axis=1)      # [M]
    
    # max по столбцам (для каждого ключевой точки в img1 находим лучшую в img0)  
    max1_indices = np.argmax(scores, axis=0)  # [N]
    
    # 2. Проверяем взаимность
    indices0 = np.arange(M)
    mutual = indices0 == max1_indices[max0_indices]
    
    # 3. Получаем оценки для взаимных совпадений
    max0_exp = np.exp(max0_values)  # преобразуем log-softmax обратно
    mscores0 = np.where(mutual, max0_exp, 0)
    
    # 4. Применяем порог
    valid = mscores0 > threshold
    
    # 5. Собираем валидные совпадения
    valid_indices_0 = indices0[valid]
    valid_indices_1 = max0_indices[valid]
    valid_scores = mscores0[valid]
    
    # 6. Выбираем топ-K совпадений
    if len(valid_scores) > 0:
        # Сортируем по убыванию уверенности
        sorted_indices = np.argsort(valid_scores)[::-1]
        k = min(max_matches, len(sorted_indices))
        
        top_indices = sorted_indices[:k]
        matches = np.stack([valid_indices_0[top_indices], valid_indices_1[top_indices]], axis=1)
        mscores = valid_scores[top_indices]
    else:
        matches = np.zeros((0, 2), dtype=np.int32)
        mscores = np.zeros((0,), dtype=scores.dtype)
    
    return matches, mscores

def postprocess_lightglue(scores: np.ndarray, 
                         kpts0: np.ndarray, 
                         kpts1: np.ndarray, 
                         threshold: float = 0.5,
                         max_matches: int = 1000):
    """
    Полная постобработка для LightGlue + SuperPoint
    Args:
        scores: матрица оценок от LightGlue [1, M, N]
        kpts0: ключевые точки первого изображения [1, N, 2] 
        kpts1: ключевые точки второго изображения [1, M, 2]
        threshold: порог уверенности для фильтрации
        max_matches: максимальное количество совпадений
    Returns:
        словарь с результатами
    """
    # 1. Фильтруем совпадения
    matches, mscores = filter_matches_numpy(scores, threshold, max_matches)
    
    # 2. Конвертируем индексы в координаты
    if len(matches) > 0:
        # Убедимся, что kpts0 и kpts1 имеют правильную размерность
        if kpts0.ndim == 3:
            kpts0 = kpts0[0]  # [1, N, 2] -> [N, 2]
        if kpts1.ndim == 3:
            kpts1 = kpts1[0]  # [1, M, 2] -> [M, 2]
            
        mkpts0 = kpts0[matches[:, 0]]
        mkpts1 = kpts1[matches[:, 1]]
    else:
        mkpts0 = np.zeros((0, 2))
        mkpts1 = np.zeros((0, 2))
    
    result = {
        'keypoints0': mkpts0,      # [K, 2] координаты на img0
        'keypoints1': mkpts1,      # [K, 2] координаты на img1  
        'matches': matches,        # [K, 2] индексы совпадений
        'confidence': mscores,     # [K] уверенность
    }
    
    return result
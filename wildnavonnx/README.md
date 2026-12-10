# WildNav ONNX (SuperPoint + LightGlue Visual Geolocation)

Визуальная геолокация дрона по спутниковым тайлам с использованием **SuperPoint (ONNX, 640×640, 800 keypoints)** + **LightGlue (ONNX)**, 4-DoF similarity RANSAC верификацией (`estimateAffinePartial2D`) и адаптивным поиском по сетке тайлов (`UniversalTileSystem`).

## Структура
- `matching.py` — инференс SuperPoint + LightGlue с кэшированием ONNX-сессий и фичей тайлов карты + потайловая 4-DoF RANSAC верификация.
- `preprocessing.py` — геометрическая коррекция кадра по `flight_yaw + gimbal_yaw`.
- `postprocessing_superpoint.py` — CPU NMS, извлечение и L2-нормализация дескрипторов.
- `postprocessing_lightglue.py` — mutual-check фильтрация совпадений.
- `utils.py` — `UniversalTileSystem` и визуализация совпадений.
- `run_benchmark.py` — автономный CLI-прогон по датасету без Jupyter.
- `main.ipynb`, `plot.ipynb`, `dataset.ipynb`, `onnx.ipynb` — ноутбуки для запуска и анализа.
- `LightGlue_ONNX/` — ONNX-раннер и веса (`superpoint_800_640x640.onnx`, `superpoint_lightglue.onnx`).
- `tests/test_wildnavonnx.py` — юнит-тесты (9/9 passed).
- `results/calculated_coordinates_fixed.csv` — результаты верификационного прогона всех 993 кадров.

> Тяжёлые каталоги датасета (`assets/`, `dataset/`, `results/*.png`, `preprocessed_images/`, `quantization_data/`) исключены из Git.

## Запуск и тесты
```bash
pip install -r requirements.txt

# Юнит-тесты
pytest -v tests/test_wildnavonnx.py

# Полный CLI-прогон (при наличии assets/map и assets/query)
python3 run_benchmark.py --quiet --output results/calculated_coordinates_fixed.csv
```

## Результаты бенчмарка (993 реальных кадра, RTX 4090 `CUDAExecutionProvider`)

| Метрика | Baseline | Исправленная версия | Разница |
|---|---:|---:|---:|
| Выбросы (`>= 60 м`) | 13 | **4** | **−69%** |
| Средняя ошибка (валидные) | 25.33 м | **21.80 м** | **−3.53 м (−13.9%)** |
| Медиана | 17.83 м | **17.57 м** | −0.26 м |
| P90 | 37.47 м | **35.65 м** | −1.82 м |
| P95 | 46.63 м | **43.57 м** | −3.06 м |
| Min | 1.24 м | **0.59 м** | −0.65 м |
| Скорость | — | **2.49 FPS** (401 мс/кадр) | кэш ONNX + тайлов |

# -*- coding: utf-8 -*-
import math
import cv2
import numpy as np
from pathlib import Path

# Local imports
from utils import process_resize, make_matching_plot_fast
from LightGlue_ONNX.onnx_runner.lightglue import LightGlueRunner
from LightGlue_ONNX.onnx_runner.utils import load_image, rgb_to_grayscale
from postprocessing_lightglue import postprocess_lightglue
from postprocessing_superpoint import SuperPoint_PostProcessor


# Кэш ONNX-сессий и предвычисленных фичей спутниковых тайлов между вызовами match_image
_RUNNER_CACHE = {}
_TILE_FEATURE_CACHE = {}


def get_cached_runner(extractor_path, lightglue_path, providers=None):
    """Загружает ONNX-модели один раз и переиспользует сессию между кадрами."""
    if providers is None:
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    cache_key = (str(extractor_path), str(lightglue_path))
    if cache_key in _RUNNER_CACHE:
        return _RUNNER_CACHE[cache_key]

    print(f'Running inference with ONNX Runtime providers: {providers}')
    try:
        runner = LightGlueRunner(
            extractor_path=extractor_path,
            lightglue_path=lightglue_path,
            providers=list(providers),
        )
        print("Loaded ONNX models")
        print(f"Активный провайдер: {runner.get_active_provider()}")
    except Exception as e:
        print(f"Error loading ONNX models: {e}")
        print("Retrying with CPU provider...")
        runner = LightGlueRunner(
            extractor_path=extractor_path,
            lightglue_path=lightglue_path,
            providers=["CPUExecutionProvider"],
        )
        print("Loaded ONNX models on CPU")

    _RUNNER_CACHE[cache_key] = runner
    return runner


def clear_caches():
    """Сбрасывает кэш моделей и тайлов карты (удобно для тестов или смены карты)."""
    _RUNNER_CACHE.clear()
    _TILE_FEATURE_CACHE.clear()


def _extract_or_get_tile_features(
    filename,
    resize,
    runner,
    post_processor,
    preprocessed_dir,
    quant_data_dir,
    tile_cache,
    save_artifacts=True,
):
    """Извлекает фичи тайла карты один раз и кэширует их по пути файла."""
    cache_key = (str(Path(filename).resolve()), tuple(resize))
    if cache_key in tile_cache:
        return tile_cache[cache_key]

    image1, scales1 = load_image(filename, resize=resize[0])
    image1_gray = rgb_to_grayscale(image1)

    original_stem = Path(filename).stem
    if save_artifacts:
        map_img_dir = preprocessed_dir / "map"
        map_img_dir.mkdir(parents=True, exist_ok=True)
        image1_gray_np = image1_gray.squeeze()
        image1_gray_uint8 = np.clip(image1_gray_np * 255.0, 0, 255).astype(np.uint8)
        cv2.imwrite(str(map_img_dir / f"{original_stem}.png"), image1_gray_uint8)

    map_frame_orig = cv2.imread(filename)
    if map_frame_orig is None:
        raise IOError(f"Could not read map tile image at {filename}")
    w_map, h_map = map_frame_orig.shape[1], map_frame_orig.shape[0]
    w_new_map, h_new_map = process_resize(w_map, h_map, resize)
    map_frame_viz = cv2.resize(map_frame_orig, (w_new_map, h_new_map), interpolation=cv2.INTER_AREA)

    scores_map1, desc_map1 = runner.run_extractor(image1_gray)
    kpts1, scores1, desc1 = post_processor(scores_map1, desc_map1)

    if save_artifacts:
        map_quant_dir = quant_data_dir / "map"
        map_quant_dir.mkdir(parents=True, exist_ok=True)
        np.save(map_quant_dir / f"{original_stem}_kpts.npy", kpts1.astype(np.float32))
        np.save(map_quant_dir / f"{original_stem}_desc.npy", desc1.astype(np.float32))

    entry = {
        "kpts1": kpts1,
        "scores1": scores1,
        "desc1": desc1,
        "map_frame_viz": map_frame_viz,
        "image_size": image1_gray.shape[-2:],
    }
    tile_cache[cache_key] = entry
    return entry


def _verify_tile_geometry(mkpts0, mkpts1, query_shape, map_shape, min_inliers=6, min_scale=0.15, max_scale=3.0):
    """
    Геометрическая верификация совпадений на тайле через 4-DoF similarity RANSAC
    (перенос + поворот + равномерный масштаб, без сдвига/отражения).
    """
    if mkpts0 is None or len(mkpts0) < min_inliers:
        return None

    M, inliers = cv2.estimateAffinePartial2D(
        mkpts0, mkpts1, method=cv2.RANSAC, ransacReprojThreshold=5.0
    )
    if M is None or inliers is None:
        return None

    inlier_count = int(np.sum(inliers))
    if inlier_count < min_inliers:
        return None

    scale = math.hypot(float(M[0, 0]), float(M[1, 0]))
    if not (min_scale <= scale <= max_scale):
        return None

    h_q, w_q = query_shape[:2]
    center_pt = np.float32([[[(w_q - 1) / 2.0, (h_q - 1) / 2.0]]])
    projected_center = cv2.transform(center_pt, M)[0, 0]
    cX_f, cY_f = float(projected_center[0]), float(projected_center[1])

    norm_x = cX_f / float(map_shape[1])
    norm_y = cY_f / float(map_shape[0])
    if not (0.0 <= norm_x <= 1.0 and 0.0 <= norm_y <= 1.0):
        return None

    return {
        "M": M,
        "inliers": inliers,
        "inlier_count": inlier_count,
        "scale": scale,
        "center": (norm_x, norm_y),
        "center_px": (cX_f, cY_f),
    }


def match_image(
    tiles_to_search=None,
    geo_images_list=None,
    drone_photo_path=None,
    query_index=None,
    runner=None,
    post_processor=None,
    tile_cache=None,
    save_artifacts=True,
    save_debug_plots=True,
    min_inliers=8,
):
    """
    Matching using SuperPoint + LightGlue with ONNX Runtime.
    Кэширует ONNX-сессии и фичи тайлов карты между кадрами.
    Сохраняет при save_artifacts=True:
    1. Препроцессированные изображения (PNG) - с оригинальными названиями
    2. Данные для квантизации LightGlue (kpts, desc в NPY) - с оригинальными названиями
    """
    center = None
    input_path = Path("assets/map/")
    output_dir = Path("results")

    # === Параметры ===
    resize = [640]
    show_keypoints = True
    match_threshold = 0.5
    max_matches = 1000

    sp_conf = {
        "nms_radius": 4,
        "max_num_keypoints": 800,
        "remove_borders": 4,
    }

    # === ONNX Модели (с кэшированием) ===
    extractor_path = "LightGlue_ONNX/weights/superpoint_800_640x640.onnx"
    lightglue_path = "LightGlue_ONNX/weights/superpoint_lightglue.onnx"

    if runner is None:
        try:
            runner = get_cached_runner(extractor_path, lightglue_path)
        except Exception as e:
            print(f"Failed to load ONNX models: {e}")
            return None, None, None, None, None, -1, None

    if post_processor is None:
        post_processor = SuperPoint_PostProcessor(sp_conf)

    if tile_cache is None:
        tile_cache = _TILE_FEATURE_CACHE

    # Загружаем дронное фото
    if drone_photo_path is None:
        drone_photo_path = input_path / "1_query_image.png"
    drone_photo_path = Path(drone_photo_path)

    print(f"Using drone photo path: {drone_photo_path}")

    drone_frame_orig = cv2.imread(str(drone_photo_path))
    if drone_frame_orig is None:
        print(f"Error: Could not read drone photo at {drone_photo_path}")
        return None, None, None, None, None, -1, None

    # Загрузка и предобработка изображения
    image0, scales0 = load_image(str(drone_photo_path), resize=resize[0])
    image0_gray = rgb_to_grayscale(image0)
    query_img_size = image0_gray.shape[-2:]

    # Для визуализации
    w, h = drone_frame_orig.shape[1], drone_frame_orig.shape[0]
    w_new, h_new = process_resize(w, h, resize)
    drone_frame_viz = cv2.resize(drone_frame_orig, (w_new, h_new), interpolation=cv2.INTER_AREA)

    # ПАЙПЛАЙН: SuperPoint Encoder + CPU PostProcessor
    scores_map0, desc_map0 = runner.run_extractor(image0_gray)
    kpts0, scores0, desc0 = post_processor(scores_map0, desc_map0)

    preprocessed_dir = Path("preprocessed_images")
    quant_data_dir = Path("quantization_data")

    if query_index is not None:
        drone_image_name = f"drone_image{query_index}"
    else:
        drone_image_name = drone_photo_path.stem

    if save_artifacts:
        query_img_dir = preprocessed_dir / "query"
        query_img_dir.mkdir(parents=True, exist_ok=True)
        image0_gray_np = image0_gray.squeeze()
        image0_gray_uint8 = np.clip(image0_gray_np * 255.0, 0, 255).astype(np.uint8)
        cv2.imwrite(str(query_img_dir / f"{drone_image_name}.png"), image0_gray_uint8)

        query_quant_dir = quant_data_dir / "query"
        query_quant_dir.mkdir(parents=True, exist_ok=True)
        np.save(query_quant_dir / f"{drone_image_name}_kpts.npy", kpts0.astype(np.float32))
        np.save(query_quant_dir / f"{drone_image_name}_desc.npy", desc0.astype(np.float32))

    print(f"Anchor (drone) features: {kpts0.shape[1]} keypoints")

    # Подготовка списка тайлов (корректная проверка на None, чтобы [] не запускал полный перебор)
    tiles_to_process = []
    if not geo_images_list:
        print("Warning: geo_images_list is empty or None. Nothing to process.")
    else:
        tile_filter = set(tiles_to_search) if tiles_to_search is not None else None
        for geo_img in geo_images_list:
            filename = getattr(geo_img, 'filename', None)
            if filename and Path(str(filename)).exists():
                if tile_filter is not None:
                    if getattr(geo_img, 'tile_number', None) in tile_filter:
                        tiles_to_process.append(geo_img)
                else:
                    tiles_to_process.append(geo_img)

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Переменные для хранения данных лучшего геометрически подтвержденного совпадения
    max_matches_count = -1
    best_inlier_count = -1
    best_geom = None
    best_geo_photo = None
    best_mkpts0, best_mkpts1 = None, None
    best_kpts1 = None
    best_mscores01 = None
    best_frame_viz = None
    best_tile_number = None
    located_image = None
    center = None
    features_mean = [0, 0]

    # ОСНОВНОЙ ЦИКЛ
    for index, geo_img in enumerate(tiles_to_process):
        filename = str(getattr(geo_img, 'filename', 'unknown'))
        tile_number = getattr(geo_img, 'tile_number', None)
        print(f" Processing {index+1}/{len(tiles_to_process)}: {Path(filename).name} -> tile {tile_number}")

        try:
            tile_data = _extract_or_get_tile_features(
                filename=filename,
                resize=resize,
                runner=runner,
                post_processor=post_processor,
                preprocessed_dir=preprocessed_dir,
                quant_data_dir=quant_data_dir,
                tile_cache=tile_cache,
                save_artifacts=save_artifacts,
            )
            kpts1 = tile_data["kpts1"]
            desc1 = tile_data["desc1"]
            map_frame_viz = tile_data["map_frame_viz"]
        except Exception as e:
            print(f"Error extracting features for tile {tile_number}: {e}")
            continue

        # Match features using LightGlue
        try:
            scores_output = runner.run_for_rknn_prepare(
                kpts0=kpts0,
                kpts1=kpts1,
                desc0=desc0,
                desc1=desc1,
                image_size=query_img_size,
            )

            result = postprocess_lightglue(
                scores=scores_output,
                kpts0=kpts0,
                kpts1=kpts1,
                threshold=match_threshold,
                max_matches=max_matches,
            )

            matches01 = result['matches']
            mscores01 = result['confidence']
            m_kpts0 = result['keypoints0']
            m_kpts1 = result['keypoints1']

            matches_count = len(matches01)

            if matches_count > 0:
                print(f"✅ Matches: {matches_count}")
            else:
                print("❌ No matches found")

        except Exception as e:
            print(f"Error in matching: {e}")
            matches_count = 0
            matches01 = np.array([])
            mscores01 = np.array([])
            m_kpts0, m_kpts1 = np.zeros((0, 2)), np.zeros((0, 2))

        # Геометрическая верификация на каждом тайле и ранжирование по числу RANSAC-инлайеров
        geom = _verify_tile_geometry(
            m_kpts0,
            m_kpts1,
            drone_frame_viz.shape,
            map_frame_viz.shape,
            min_inliers=min_inliers,
        )
        if geom is not None:
            inlier_cnt = geom["inlier_count"]
            if (inlier_cnt > best_inlier_count) or (
                inlier_cnt == best_inlier_count and matches_count > max_matches_count
            ):
                best_inlier_count = inlier_cnt
                best_geom = geom
                max_matches_count = matches_count
                best_geo_photo = geo_img
                best_tile_number = tile_number
                best_mkpts0 = m_kpts0
                best_mkpts1 = m_kpts1
                best_kpts1 = kpts1
                best_mscores01 = mscores01
                best_frame_viz = map_frame_viz.copy()
                print(
                    f"🏆 New best verified match: {inlier_cnt} inliers / {matches_count} matches "
                    f"with tile {best_tile_number} (scale={geom['scale']:.2f})"
                )

        # Визуализация
        if save_debug_plots:
            color = mscores01 if matches_count > 0 else []
            out = make_matching_plot_fast(
                drone_frame_viz, map_frame_viz,
                kpts0[0], kpts1[0], m_kpts0, m_kpts1,
                color, text=[f'Matches: {matches_count}', f'Tile: {tile_number}'],
                path=None, show_keypoints=show_keypoints,
                small_text=[f'Index: {index}', f'File: {Path(filename).name}'],
            )
            cv2.imwrite(str(output_dir / f'matches_{index:06d}.png'), out)

    print(f"Finished. Processed {len(tiles_to_process)} map tiles")

    # Финальная визуализация лучшего геометрически подтвержденного совпадения
    if best_geom is not None and best_mkpts0 is not None:
        try:
            M = best_geom["M"]
            inliers = best_geom["inliers"]
            inlier_count = best_geom["inlier_count"]
            center = best_geom["center"]
            cX_f, cY_f = best_geom["center_px"]

            inlier_mask = inliers.ravel().astype(bool)
            features_mean = np.mean(best_mkpts1[inlier_mask], axis=0)

            h_q, w_q = drone_frame_viz.shape[:2]
            pts = np.float32([[0, 0], [0, h_q - 1], [w_q - 1, h_q - 1], [w_q - 1, 0]]).reshape(-1, 1, 2)
            dst = cv2.transform(pts, M)

            frame_with_box = cv2.polylines(
                best_frame_viz.copy(), [np.int32(np.round(dst))], True, (255, 255, 255), 3, cv2.LINE_AA
            )
            cv2.circle(frame_with_box, (int(round(cX_f)), int(round(cY_f))), 10, (255, 0, 255), 5)

            drone_with_point = drone_frame_viz.copy()
            mean_q = np.mean(best_mkpts0[inlier_mask], axis=0)
            cv2.circle(drone_with_point, (int(round(mean_q[0])), int(round(mean_q[1]))), 10, (255, 0, 0), 2)

            located_image = make_matching_plot_fast(
                drone_with_point, frame_with_box,
                kpts0[0], best_kpts1[0], best_mkpts0, best_mkpts1,
                best_mscores01,
                text=[f'Best Matches: {max_matches_count} (inliers: {inlier_count})', f'Tile: {best_tile_number}'],
                path=None, show_keypoints=show_keypoints,
            )
        except Exception as e:
            print(f"Error in final perspective transform: {e}")

    print(f"Best match: {best_inlier_count} inliers ({max_matches_count} matches) with tile {best_tile_number}")

    return best_geo_photo, center, located_image, features_mean, drone_frame_viz, max_matches_count, best_tile_number

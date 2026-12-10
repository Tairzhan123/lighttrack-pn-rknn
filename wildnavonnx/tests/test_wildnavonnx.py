import json
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Stub onnxruntime so matching/LightGlueRunner tests run without onnxruntime installed
if "onnxruntime" not in sys.modules:
    ort_stub = types.ModuleType("onnxruntime")
    ort_stub.InferenceSession = MagicMock()
    ort_stub.SessionOptions = MagicMock()
    sys.modules["onnxruntime"] = ort_stub

import matching
import postprocessing_lightglue
import postprocessing_superpoint as sp_post
import preprocessing
import utils


def test_warp_image_applies_gimbal_yaw():
    # Create an asymmetric image (bright quadrant in top-left)
    img = np.zeros((100, 160, 3), dtype=np.uint8)
    img[10:40, 10:60] = 255

    base = preprocessing.DroneImage(
        image_path=Path("dummy.png"),
        geo_point=preprocessing.GeoPoint(43.5, 76.8, 70.0),
        camera_orientation=preprocessing.Orientation(0.0, -90.0, 0.0),
        drone_orientation=preprocessing.Orientation(0.0, 0.0, 0.0),
        image=img.copy(),
    )
    rotated = preprocessing.DroneImage(
        image_path=Path("dummy.png"),
        geo_point=preprocessing.GeoPoint(43.5, 76.8, 70.0),
        camera_orientation=preprocessing.Orientation(0.0, -90.0, 90.0),
        drone_orientation=preprocessing.Orientation(0.0, 0.0, 0.0),
        image=img.copy(),
    )

    proc = preprocessing.QueryProcessor(processings=["warp"])
    out_base = proc(base).image
    out_rot = proc(rotated).image

    assert out_base.shape[0] == out_base.shape[1]
    assert out_rot.shape[0] == out_rot.shape[1]
    # Before fix, R_gimbal canceled out and both images were identical
    assert not np.array_equal(out_base, out_rot)


def test_apply_advanced_correction_fallback_works_and_is_square(monkeypatch):
    def _boom(self, query):
        raise RuntimeError("forced warp failure")

    monkeypatch.setattr(preprocessing.QueryProcessor, "__call__", _boom)
    drone_obj = types.SimpleNamespace(
        filename=Path("dummy.png"),
        latitude=43.5,
        longitude=76.8,
        altitude=70.0,
        gimball_roll=0.0,
        gimball_pitch=-90.0,
        gimball_yaw=-4.3,
        flight_roll=0.0,
        flight_pitch=0.0,
        flight_yaw=139.3,
    )
    img = np.zeros((108, 192, 3), dtype=np.uint8)
    corrected, total_yaw, used_adv = preprocessing.apply_advanced_correction(drone_obj, img)
    assert used_adv is False
    assert total_yaw == pytest.approx(135.0)
    assert corrected.shape[0] == corrected.shape[1]


def test_create_drone_image_from_csv_column_order(tmp_path):
    img_path = tmp_path / "frame.png"
    cv2.imwrite(str(img_path), np.zeros((16, 16, 3), dtype=np.uint8))
    # Filename,Lat,Lon,Alt,Gimball_Roll,Gimball_Yaw,Gimball_Pitch,Flight_Roll,Flight_Yaw,Flight_Pitch
    row = ["frame.png", "43.5", "76.8", "71.3", "0.1", "-4.3", "-90.0", "0.2", "139.3", "0.3"]
    di = preprocessing.create_drone_image_from_csv(row, tmp_path)
    assert di.camera_orientation.roll == pytest.approx(0.1)
    assert di.camera_orientation.yaw == pytest.approx(-4.3)
    assert di.camera_orientation.pitch == pytest.approx(-90.0)
    assert di.drone_orientation.roll == pytest.approx(0.2)
    assert di.drone_orientation.yaw == pytest.approx(139.3)
    assert di.drone_orientation.pitch == pytest.approx(0.3)


def test_simple_nms_does_not_suppress_border_near_zeros():
    scores = np.zeros((40, 40), dtype=np.float32)
    # Two strong keypoints right next to a large all-zero black padding region
    scores[20, 20] = 0.9
    scores[20, 15] = 0.7  # distance 5 > nms_radius=4 from (20,20), adjacent to zero border
    out = sp_post.simple_nms_numpy(scores, nms_radius=4)
    assert out[20, 20] == pytest.approx(0.9)
    assert out[20, 15] == pytest.approx(0.7)


def test_superpoint_postprocessor_padding_and_none_and_nonsquare():
    # Non-square descriptor map check
    desc = np.zeros((1, 4, 20, 40), dtype=np.float32)
    desc[0, 0, :, :] = np.linspace(0, 1, 20)[:, None]  # varies along Y
    desc[0, 1, :, :] = np.linspace(0, 1, 40)[None, :]  # varies along X
    # Bottom-right pixel (319.0, 159.0) in 160x320 image -> (319-3.5)/315.5 = 1.0, (159-3.5)/155.5 = 1.0
    kpts = np.array([[[319.0, 159.0]]], dtype=np.float32)
    sampled = sp_post.sample_descriptors_numpy(kpts, desc)
    assert sampled[0, 0, 0] == pytest.approx(1.0, abs=1e-4)
    assert sampled[0, 0, 1] == pytest.approx(1.0, abs=1e-4)

    # Padding with zeros instead of duplicating last keypoint
    pp = sp_post.SuperPoint_PostProcessor({"nms_radius": 2, "max_num_keypoints": 10, "remove_borders": 2})
    scores = np.zeros((1, 32, 32), dtype=np.float32)
    scores[0, 10, 10] = 0.8
    scores[0, 20, 20] = 0.6
    desc_map = np.ones((1, 256, 4, 4), dtype=np.float32)
    k_out, s_out, d_out = pp(scores, desc_map)
    assert k_out.shape == (1, 10, 2)
    assert s_out.shape == (1, 10)
    assert d_out.shape == (1, 10, 256)
    assert np.all(s_out[0, 2:] == 0.0)
    assert np.all(k_out[0, 2:] == 0.0)
    assert np.all(d_out[0, 2:] == 0.0)

    # max_num_keypoints=None should not crash
    pp_none = sp_post.SuperPoint_PostProcessor({"nms_radius": 2, "max_num_keypoints": None, "remove_borders": 2})
    k_n, s_n, d_n = pp_none(scores, desc_map)
    assert k_n.shape == (1, 2, 2)


def test_tile_system_handles_tile_zero_and_status():
    ts = utils.UniversalTileSystem()
    ts.grid_width = 9
    ts.grid_height = 11
    ts.max_search_radius = 11
    ts.current_tile = 0
    ts.confidence_count = 1
    ts.initialized_from_gps = True

    tiles = ts.get_tiles_to_search()
    assert tiles == [0, 1, 9, 10]
    status = ts.get_search_status()
    assert status["initialized_from_gps"] is True
    assert status["current_tile"] == 0

    # expand_search_area safe when max_search_radius is None
    ts2 = utils.UniversalTileSystem()
    ts2.expand_search_area()  # must not raise TypeError


def test_make_matching_plot_fast_draws_text_on_zero_matches(tmp_path):
    img0 = np.zeros((64, 64, 3), dtype=np.uint8)
    img1 = np.zeros((64, 64, 3), dtype=np.uint8)
    out_path = tmp_path / "zero.png"
    out = utils.make_matching_plot_fast(
        img0, img1, np.zeros((0, 2)), np.zeros((0, 2)),
        np.zeros((0, 2)), np.zeros((0, 2)),
        color=[], text=["Matches: 0"], path=out_path,
    )
    assert out_path.exists()
    # White text pixels must have been drawn onto the black canvas
    assert np.any(out[:, :64] > 0)


def test_matching_caches_tiles_and_projects_exact_center(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    matching.clear_caches()

    # Create dummy query and 2 tile images
    q_path = tmp_path / "query.png"
    t0_path = tmp_path / "sat_map_0000.png"
    t1_path = tmp_path / "sat_map_0001.png"
    for p in (q_path, t0_path, t1_path):
        cv2.imwrite(str(p), np.full((640, 640, 3), 128, dtype=np.uint8))

    geo_list = [
        types.SimpleNamespace(filename=t0_path, tile_number=0),
        types.SimpleNamespace(filename=t1_path, tile_number=1),
    ]

    # Build a synthetic runner: tile 0 matches with exact translation (+100, +50), tile 1 has 0 matches
    rng = np.random.default_rng(7)
    base_kpts0 = rng.uniform(50.0, 500.0, size=(1, 20, 2)).astype(np.float32)
    base_kpts1_t0 = base_kpts0 + np.array([[[100.0, 50.0]]], dtype=np.float32)
    base_kpts1_t1 = rng.uniform(50.0, 500.0, size=(1, 20, 2)).astype(np.float32)
    dummy_desc = np.ones((1, 20, 256), dtype=np.float32)

    extractor_calls = []

    class _FakeRunner:
        def run_extractor(self, img):
            extractor_calls.append(img.shape)
            return np.zeros((1, 640, 640), dtype=np.float32), np.zeros((1, 256, 80, 80), dtype=np.float32)

        def run_for_rknn_prepare(self, kpts0, kpts1, desc0, desc1, image_size=(640, 640)):
            scores = np.full((1, 20, 20), -10.0, dtype=np.float32)
            # Match tile 0 strongly along diagonal
            if np.allclose(kpts1, base_kpts1_t0):
                for idx in range(20):
                    scores[0, idx, idx] = np.log(0.95)
            return scores

    call_seq = iter([
        (base_kpts0, np.ones((1, 20)), dummy_desc),
        (base_kpts1_t0, np.ones((1, 20)), dummy_desc),
        (base_kpts1_t1, np.ones((1, 20)), dummy_desc),
        (base_kpts0, np.ones((1, 20)), dummy_desc),  # 2nd match_image call: only query should extract!
    ])

    runner = _FakeRunner()
    pp = lambda sm, dm: next(call_seq)
    tile_cache = {}

    res1 = matching.match_image(
        tiles_to_search=[0, 1],
        geo_images_list=geo_list,
        drone_photo_path=str(q_path),
        runner=runner,
        post_processor=pp,
        tile_cache=tile_cache,
        save_artifacts=False,
        save_debug_plots=False,
    )
    # 1 query + 2 tiles = 3 extractor calls
    assert len(extractor_calls) == 3
    best_geo, center, located_img, _, _, max_matches, best_tile = res1
    assert best_tile == 0
    assert max_matches == 20
    # Query center is (319.5, 319.5) -> shifted by (+100, +50) -> (419.5, 369.5) / 640
    assert center[0] == pytest.approx(419.5 / 640.0, abs=1e-3)
    assert center[1] == pytest.approx(369.5 / 640.0, abs=1e-3)
    assert located_img is not None

    # Second call should reuse cached tiles -> only 1 new extractor call (for query)!
    res2 = matching.match_image(
        tiles_to_search=[0, 1],
        geo_images_list=geo_list,
        drone_photo_path=str(q_path),
        runner=runner,
        post_processor=pp,
        tile_cache=tile_cache,
        save_artifacts=False,
        save_debug_plots=False,
    )
    assert len(extractor_calls) == 4
    assert res2[6] == 0


def test_notebooks_are_valid_json_and_python():
    for nb_name in ("main.ipynb", "plot.ipynb", "dataset.ipynb"):
        nb_path = ROOT / nb_name
        data = json.loads(nb_path.read_text(encoding="utf-8"))
        for cell in data["cells"]:
            if cell["cell_type"] == "code" and cell["source"]:
                compile("".join(cell["source"]), nb_name, "exec")

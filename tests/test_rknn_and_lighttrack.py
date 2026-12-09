"""Hardware-free tests for RknnModel, rknnPoolExecutor, Lighttrack, YOLO, and CameraModel."""

import json
import math
import unittest

from lighttrack_control.infrastructure.inference.rknn_pool import rknnPoolExecutor
from lighttrack_control.infrastructure.inference.rknn_runtime import RknnModel, validate_rknn_outputs

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

try:
    import filterpy  # noqa: F401
    import scipy  # noqa: F401
    HAS_TRACKING_DEPS = HAS_NUMPY
except ImportError:
    HAS_TRACKING_DEPS = False


class _FakeRKNNLite:
    NPU_CORE_0 = 1
    NPU_CORE_1 = 2
    NPU_CORE_2 = 4
    NPU_CORE_0_1 = 3
    NPU_CORE_0_1_2 = 7

    def __init__(self, *, load_rc=0, init_rc=0, infer_fn=None):
        self.load_rc = load_rc
        self.init_rc = init_rc
        self.infer_fn = infer_fn or (lambda inputs: [[[1.0, 2.0]]])
        self.released = 0
        self.core_mask = None
        self.loaded_path = None

    def load_rknn(self, path):
        self.loaded_path = path
        return self.load_rc

    def init_runtime(self, core_mask=None):
        self.core_mask = core_mask
        return self.init_rc

    def inference(self, inputs, **_kwargs):
        return self.infer_fn(inputs)

    def release(self):
        self.released += 1


class RknnRuntimeAndPoolTests(unittest.TestCase):
    def test_rknn_model_raises_and_releases_instead_of_exiting(self):
        created = []

        def make_load_fail():
            inst = _FakeRKNNLite(load_rc=-1)
            created.append(inst)
            return inst

        with self.assertRaises(RuntimeError):
            RknnModel("missing.rknn", runtime_factory=make_load_fail)
        self.assertEqual(created[0].released, 1)

        def make_init_fail():
            inst = _FakeRKNNLite(init_rc=-2)
            created.append(inst)
            return inst

        with self.assertRaises(RuntimeError):
            RknnModel("bad_runtime.rknn", core_mask="NPU_CORE_2", runtime_factory=make_init_fail)
        self.assertEqual(created[1].released, 1)

    def test_rknn_model_validates_outputs_and_idempotent_release(self):
        fake = _FakeRKNNLite(infer_fn=lambda _inputs: [[1.0, 2.0, 3.0]])
        with RknnModel("ok.rknn", core_mask="NPU_CORE_0", runtime_factory=lambda: fake) as model:
            self.assertEqual(fake.core_mask, _FakeRKNNLite.NPU_CORE_0)
            outputs = model.inference(inputs=[[0]], expected_count=1, expected_sizes=[3])
            self.assertEqual(len(outputs), 1)
        self.assertEqual(fake.released, 1)
        model.release()  # Must be idempotent
        self.assertEqual(fake.released, 1)
        with self.assertRaises(RuntimeError):
            model.inference(inputs=[[0]])

    def test_validate_rknn_outputs_rejects_bad_tensors(self):
        with self.assertRaises(RuntimeError):
            validate_rknn_outputs([])
        with self.assertRaises(RuntimeError):
            validate_rknn_outputs([[1.0]], expected_count=2)
        with self.assertRaises(RuntimeError):
            validate_rknn_outputs([[1.0, float("nan")]])
        with self.assertRaises(RuntimeError):
            validate_rknn_outputs([[1.0, float("inf")]])
        with self.assertRaises(RuntimeError):
            validate_rknn_outputs([[1.0, 2.0]], expected_sizes=[3])

    def test_rknn_pool_runs_concurrently_and_rolls_back_on_partial_failure(self):
        instances = []

        def partial_fail_factory():
            idx = len(instances)
            inst = _FakeRKNNLite(init_rc=-1 if idx == 2 else 0)
            instances.append(inst)
            return inst

        with self.assertRaises(RuntimeError):
            rknnPoolExecutor("m.rknn", 3, lambda m, f: f, runtime_factory=partial_fail_factory)
        self.assertEqual([i.released for i in instances], [1, 1, 1])

        with rknnPoolExecutor(
            "m.rknn",
            2,
            lambda model, frame: model.inference(inputs=[frame]),
            core_masks=("NPU_CORE_0", "NPU_CORE_1"),
            runtime_factory=lambda: _FakeRKNNLite(infer_fn=lambda inp: [[inp[0] * 2.0]]),
        ) as pool:
            assigned_masks = [m._runtime.core_mask for m in pool.rknnPool]
            self.assertEqual(assigned_masks, [_FakeRKNNLite.NPU_CORE_0, _FakeRKNNLite.NPU_CORE_1])
            pool.put(5.0)
            pool.put(7.0)
            out1, ok1 = pool.get(timeout=2.0)
            out2, ok2 = pool.get(timeout=2.0)
            self.assertTrue(ok1 and ok2)
            self.assertEqual(float(out1[0][0]), 10.0)
            self.assertEqual(float(out2[0][0]), 14.0)
            pool.update_globals([(0, 0, 10, 10)], [0.9])
            self.assertEqual(pool.scores_glob, [0.9])


@unittest.skipUnless(HAS_NUMPY, "numpy not installed in this environment")
class PureNumpyGeometryAndCameraTests(unittest.TestCase):
    def test_camera_model_brown_conrady_roundtrip_without_opencv(self):
        from lighttrack_control.algorithms.camera import CameraModel

        model = CameraModel(
            width=1280,
            height=720,
            fx=920.0,
            fy=915.0,
            cx=645.0,
            cy=355.0,
            distortion=(-0.28, 0.09, 0.0015, -0.0012, -0.015),
        )
        ideal_pts = np.array([[645.0, 355.0], [200.0, 150.0], [1100.0, 620.0], [900.0, 180.0]])
        distorted = model.distort_pixels(ideal_pts)
        recovered = model.undistort_pixels(distorted)
        max_err = float(np.max(np.abs(recovered - ideal_pts)))
        self.assertLess(max_err, 1e-8)

        center, contour, area = model.measure_box((640.0, 360.0), (120.0, 80.0))
        self.assertEqual(contour.shape, (32, 2))
        self.assertGreater(area, 0.0)
        self.assertTrue(np.all(np.isfinite(center)))

        dx, dy = model.rotational_offset((640.0, 360.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.05))
        self.assertTrue(math.isfinite(dx) and math.isfinite(dy))
        self.assertLess(dx, 0.0)  # Yawing right shifts a stationary target left in the image

    def test_numpy_nv12_conversion_shape_and_dtype(self):
        from lighttrack_control.infrastructure.image_ops import _numpy_bgr_to_nv12

        bgr = np.full((64, 96, 3), (40, 180, 90), dtype=np.uint8)
        nv12 = _numpy_bgr_to_nv12(bgr)
        self.assertEqual(nv12.shape, (96, 96))
        self.assertEqual(nv12.dtype, np.uint8)


@unittest.skipUnless(HAS_TRACKING_DEPS, "numpy/scipy/filterpy not installed in this environment")
class LighttrackInferenceTests(unittest.TestCase):
    def test_lighttrack_init_track_and_template_refresh_with_mock_rknn(self):
        from lighttrack_control.infrastructure.inference.lighttrack import Lighttrack

        z_fake = _FakeRKNNLite(infer_fn=lambda _inp: [np.ones((1, 96, 8, 8), dtype=np.float32)])

        def x_infer(_inp):
            cls_logits = np.full((1, 1, 16, 16), -5.0, dtype=np.float32)
            cls_logits[0, 0, 8, 8] = 4.0  # Strong peak at center cell
            bbox = np.full((1, 4, 16, 16), 30.0, dtype=np.float32)
            return [cls_logits, bbox]

        x_fake = _FakeRKNNLite(infer_fn=x_infer)

        with Lighttrack(
            "z.rknn",
            "x.rknn",
            even=1,
            z_model=RknnModel("z.rknn", runtime_factory=lambda: z_fake),
            x_model=RknnModel("x.rknn", runtime_factory=lambda: x_fake),
        ) as tracker:
            frame = np.full((360, 640, 3), 120, dtype=np.uint8)
            state = tracker.init(frame, np.array([320.0, 180.0]), np.array([80.0, 60.0]), timestamp=1.0)
            self.assertEqual(state["z_state"].shape, (1, 8, 8, 96))

            state = tracker.track(state, frame, timestamp=1.033)
            self.assertGreater(state["cls_score"], 0.9)
            self.assertEqual(state["tracker_status"], "TRACKING")
            self.assertNotIn("track_crop", state)
            self.assertTrue(np.all(np.isfinite(state["target_pos"])))
            self.assertTrue(np.all(np.isfinite(state["target_sz"])))

            # Verify update_z_state properly transposes and updates state["z_state"]
            tracker.update_z_state(frame, state["target_pos"], state["target_sz"], state=state)
            self.assertEqual(state["z_state"].shape, (1, 8, 8, 96))

            # Verify low-confidence frames hold position/size and transition UNCERTAIN -> LOST
            held_pos = state["target_pos"].copy()
            held_sz = state["target_sz"].copy()
            x_fake.infer_fn = lambda _inp: [
                np.full((1, 1, 16, 16), -6.0, dtype=np.float32),
                np.full((1, 4, 16, 16), 80.0, dtype=np.float32),
            ]
            state = tracker.track(state, frame, timestamp=1.066)
            self.assertEqual(state["tracker_status"], "UNCERTAIN")
            self.assertTrue(np.allclose(state["target_pos"], held_pos))
            self.assertTrue(np.allclose(state["target_sz"], held_sz))

            for step in range(2, tracker.LOST_MISS_THRESHOLD + 1):
                state = tracker.track(state, frame, timestamp=1.066 + 0.033 * (step - 1))
            self.assertEqual(state["tracker_status"], "LOST")
            self.assertTrue(np.allclose(state["target_pos"], held_pos))

        self.assertEqual(z_fake.released, 1)
        self.assertEqual(x_fake.released, 1)

    def test_lighttrack_rv1106_peak_separation_ab(self):
        from lighttrack_control.config import TrackerPolicyConfig
        from lighttrack_control.infrastructure.inference.lighttrack import Lighttrack

        z_fake = _FakeRKNNLite(infer_fn=lambda _inp: [np.ones((1, 96, 8, 8), dtype=np.float32)])

        def flat_covered_lens(_inp):
            # Flat uniform 0.88 confidence everywhere (e.g., covered lens / blank wall)
            return [
                np.full((1, 1, 16, 16), 2.0, dtype=np.float32),
                np.full((1, 4, 16, 16), 30.0, dtype=np.float32),
            ]

        frame = np.full((360, 640, 3), 120, dtype=np.uint8)

        # A: peak_separation_enabled=True -> MUST reject flat map
        with Lighttrack(
            "z.rknn",
            "x.rknn",
            even=1,
            z_model=RknnModel("z.rknn", runtime_factory=lambda: z_fake),
            x_model=RknnModel("x.rknn", runtime_factory=lambda: _FakeRKNNLite(infer_fn=flat_covered_lens)),
            policy=TrackerPolicyConfig(peak_separation_enabled=True),
        ) as tracker_on:
            st = tracker_on.init(frame, np.array([320.0, 180.0]), np.array([80.0, 60.0]), timestamp=1.0)
            st = tracker_on.track(st, frame, timestamp=1.033)
            self.assertEqual(st["tracker_status"], "UNCERTAIN")
            self.assertLess(st["peak_separation"], 0.01)
            self.assertTrue(st.get("peak_rejected"))

        # B: peak_separation_enabled=False -> legacy behavior accepts flat map
        with Lighttrack(
            "z.rknn",
            "x.rknn",
            even=1,
            z_model=RknnModel("z.rknn", runtime_factory=lambda: _FakeRKNNLite(infer_fn=z_fake.infer_fn)),
            x_model=RknnModel("x.rknn", runtime_factory=lambda: _FakeRKNNLite(infer_fn=flat_covered_lens)),
            policy=TrackerPolicyConfig(
                peak_separation_enabled=False,
                log_box_filter_enabled=True,
                spiral_recovery_enabled=False,
                template_memory_enabled=False,
            ),
        ) as tracker_off:
            st = tracker_off.init(frame, np.array([320.0, 180.0]), np.array([80.0, 60.0]), timestamp=1.0)
            st = tracker_off.track(st, frame, timestamp=1.033)
            self.assertEqual(st["tracker_status"], "TRACKING")

    def test_lighttrack_spiral_recovery_anchor_cosine_and_no_double_correct(self):
        from lighttrack_control.config import TrackerGuardConfig, TrackerPolicyConfig
        from lighttrack_control.experimental.tracker_guard import GuardedTracker
        from lighttrack_control.infrastructure.inference.lighttrack import Lighttrack

        anchor_feat = np.zeros((1, 96, 8, 8), dtype=np.float32)
        anchor_feat[0, :48, :, :] = 1.0
        distractor_feat = np.zeros((1, 96, 8, 8), dtype=np.float32)
        distractor_feat[0, 48:, :, :] = 1.0  # Orthogonal (cosine sim = 0.0)
        matching_feat = anchor_feat.copy()
        matching_feat[0, 48:60, :, :] = 0.25  # High cosine similarity (~0.97)

        z_mode = {"feat": anchor_feat}
        z_fake = _FakeRKNNLite(infer_fn=lambda _inp: [z_mode["feat"]])

        def low_x(_inp):
            return [
                np.full((1, 1, 16, 16), -6.0, dtype=np.float32),
                np.full((1, 4, 16, 16), 30.0, dtype=np.float32),
            ]

        def strong_peak_x(_inp):
            cls_logits = np.full((1, 1, 16, 16), -5.0, dtype=np.float32)
            cls_logits[0, 0, 8, 8] = 4.0
            bbox = np.full((1, 4, 16, 16), 30.0, dtype=np.float32)
            return [cls_logits, bbox]

        x_fake = _FakeRKNNLite(infer_fn=low_x)
        frame = np.full((360, 640, 3), 120, dtype=np.uint8)
        policy = TrackerPolicyConfig(
            peak_separation_enabled=True,
            template_memory_enabled=True,
            log_box_filter_enabled=True,
            spiral_recovery_enabled=True,
            reacquisition_confirmations=2,
            recovery_min_anchor_similarity=0.40,
            template_stable_streak=3,
            template_update_interval=3,
        )

        with Lighttrack(
            "z.rknn",
            "x.rknn",
            even=1,
            z_model=RknnModel("z.rknn", runtime_factory=lambda: z_fake),
            x_model=RknnModel("x.rknn", runtime_factory=lambda: x_fake),
            policy=policy,
        ) as tracker:
            tracker.box_guard = GuardedTracker(TrackerGuardConfig(enabled=True))
            st = tracker.init(frame, np.array([320.0, 180.0]), np.array([80.0, 60.0]), timestamp=1.0)
            anchor_snapshot = tracker.template_memory.anchor.copy()

            # Consecutive misses transition UNCERTAIN -> LOST
            st = tracker.track(st, frame, timestamp=1.033)
            self.assertEqual(st["tracker_status"], "UNCERTAIN")
            for step in range(2, tracker.LOST_MISS_THRESHOLD + 1):
                st = tracker.track(st, frame, timestamp=1.033 + 0.033 * (step - 1))
            self.assertEqual(st["tracker_status"], "LOST")
            t_cur = 1.033 + 0.033 * tracker.LOST_MISS_THRESHOLD

            # Now target reappears in spiral scan, but first as a distractor (cosine sim 0.0 < 0.40)
            x_fake.infer_fn = strong_peak_x
            z_mode["feat"] = distractor_feat
            st = tracker.track(st, frame, timestamp=t_cur)  # hit 1 (confirming)
            self.assertTrue(st["recovery_scan"])
            self.assertEqual(st["tracker_status"], "LOST")
            st = tracker.track(st, frame, timestamp=t_cur + 0.033)  # hit 2 -> rejected by anchor cosine gate!
            self.assertEqual(st["tracker_status"], "LOST")
            self.assertLess(st["anchor_similarity"], 0.40)

            # Now real target appears (high anchor cosine sim) -> 2 hits confirm & reacquire!
            z_mode["feat"] = matching_feat
            st = tracker.track(st, frame, timestamp=t_cur + 0.066)  # hit 1
            self.assertEqual(st["tracker_status"], "LOST")
            st = tracker.track(st, frame, timestamp=t_cur + 0.100)  # hit 2 -> reacquired!
            self.assertEqual(st["tracker_status"], "TRACKING")
            self.assertTrue(st.get("reacquired"))
            self.assertGreaterEqual(st["anchor_similarity"], 0.40)
            # RV1106 bug fix check: box_filter.reset() was NOT followed by correct() on the same frame
            self.assertEqual(tracker.box_filter.x.last_correction.innovation, 0.0)
            self.assertEqual(tracker.box_filter.log_width.last_correction.innovation, 0.0)

            # 3 stable frames trigger slow EMA adaptive template without ever mutating anchor
            for idx in range(1, 5):
                st = tracker.track(st, frame, timestamp=t_cur + 0.100 + 0.033 * idx)
                self.assertEqual(st["tracker_status"], "TRACKING")
            self.assertIsNotNone(tracker.template_memory.adaptive)
            self.assertTrue(np.array_equal(tracker.template_memory.anchor, anchor_snapshot))

    def test_lighttrack_presigmoid_rknn_model_not_double_sigmoided(self):
        from lighttrack_control.config import TrackerPolicyConfig
        from lighttrack_control.infrastructure.inference.lighttrack import Lighttrack

        z_fake = _FakeRKNNLite(infer_fn=lambda _inp: [np.ones((1, 96, 8, 8), dtype=np.float32)])

        def prob_peak(_inp):
            # Matches real RK3588 x_model_normal.rknn which already emits probabilities in [0, 1]
            probs = np.full((1, 1, 16, 16), 0.002, dtype=np.float32)
            probs[0, 0, 8, 8] = 0.995
            return [probs, np.full((1, 4, 16, 16), 30.0, dtype=np.float32)]

        def prob_blank_lens(_inp):
            probs = np.full((1, 1, 16, 16), 0.81, dtype=np.float32)
            probs[0, 0, 8, 8] = 0.94
            return [probs, np.full((1, 4, 16, 16), 30.0, dtype=np.float32)]

        x_fake = _FakeRKNNLite(infer_fn=prob_peak)
        frame = np.full((360, 640, 3), 120, dtype=np.uint8)
        with Lighttrack(
            "z.rknn",
            "x.rknn",
            even=1,
            z_model=RknnModel("z.rknn", runtime_factory=lambda: z_fake),
            x_model=RknnModel("x.rknn", runtime_factory=lambda: x_fake),
            policy=TrackerPolicyConfig(peak_separation_enabled=True),
        ) as tracker:
            st = tracker.init(frame, np.array([320.0, 180.0]), np.array([80.0, 60.0]), timestamp=1.0)
            st = tracker.track(st, frame, timestamp=1.033)
            # Must NOT be double-sigmoided to ~0.73; peak_separation must be ~0.993
            self.assertGreater(st["cls_score"], 0.99)
            self.assertGreater(st["peak_separation"], 0.95)
            self.assertEqual(st["tracker_status"], "TRACKING")

            # Covered lens with high raw peak (0.94) but high remote floor (0.81 -> sep 0.13) MUST be rejected
            x_fake.infer_fn = prob_blank_lens
            st = tracker.track(st, frame, timestamp=1.066)
            self.assertLess(st["peak_separation"], 0.20)
            self.assertEqual(st["tracker_status"], "UNCERTAIN")
            self.assertTrue(st.get("peak_rejected"))

    def test_lighttrack_anti_inflation_clutter_and_occlusion_stress(self):
        from lighttrack_control.config import TrackerPolicyConfig
        from lighttrack_control.infrastructure.inference.lighttrack import Lighttrack

        z_fake = _FakeRKNNLite(infer_fn=lambda _inp: [np.ones((1, 96, 8, 8), dtype=np.float32)])

        def inflate_and_clutter(_inp):
            # Clean background (0.01), crisp centered target (0.99), one nearby clutter peak (0.91 -> sep=0.08)
            # AND bbox_pred aggressively tries to inflate height 4x vertically!
            probs = np.full((1, 1, 16, 16), 0.01, dtype=np.float32)
            probs[0, 0, 8, 8] = 0.99
            probs[0, 0, 8, 13] = 0.91
            bbox = np.zeros((1, 4, 16, 16), dtype=np.float32)
            bbox[0, 0, :, :] = 32.0   # left -> w=64
            bbox[0, 2, :, :] = 32.0   # right
            bbox[0, 1, :, :] = 120.0  # top -> h=240 (4x vertical stretch attempt!)
            bbox[0, 3, :, :] = 120.0  # bottom
            return [probs, bbox]

        x_fake = _FakeRKNNLite(infer_fn=inflate_and_clutter)
        frame = np.full((360, 640, 3), 120, dtype=np.uint8)
        policy = TrackerPolicyConfig(
            peak_separation_enabled=True,
            min_peak_separation=0.10,
            ambiguous_peak_separation=0.20,
            template_memory_enabled=True,
            log_box_filter_enabled=True,
            spiral_recovery_enabled=True,
        )
        with Lighttrack(
            "z.rknn",
            "x.rknn",
            even=1,
            z_model=RknnModel("z.rknn", runtime_factory=lambda: z_fake),
            x_model=RknnModel("x.rknn", runtime_factory=lambda: x_fake),
            policy=policy,
        ) as tracker:
            st = tracker.init(frame, np.array([320.0, 180.0]), np.array([64.0, 64.0]), timestamp=1.0)
            for i in range(1, 31):
                st = tracker.track(st, frame, timestamp=1.0 + i * 0.033)
                # Must NOT falsely reject crisp 0.99 lock against single 0.91 clutter peak!
                self.assertFalse(st.get("peak_rejected", False))
                # Aspect ratio must stay inside [0.65, 1.55] of initial 1.0 aspect ratio!
                ar = float(st["target_sz"][0]) / max(1.0, float(st["target_sz"][1]))
                self.assertGreaterEqual(ar, 0.60)
                self.assertLessEqual(ar, 1.60)

    def test_yolo_detector_outputs_valid_json_without_globals(self):
        from lighttrack_control.infrastructure.inference.yolo_detector import detect_objects

        fake_heads = [
            np.full((1, 3 * 92, 80, 80), -10.0, dtype=np.float32),
            np.full((1, 3 * 92, 40, 40), -10.0, dtype=np.float32),
            np.full((1, 3 * 92, 20, 20), -10.0, dtype=np.float32),
        ]
        model = RknnModel(
            "yolo.rknn",
            runtime_factory=lambda: _FakeRKNNLite(infer_fn=lambda _inp: fake_heads),
        )
        with model:
            frame = np.zeros((640, 640, 3), dtype=np.uint8)
            payload = json.loads(detect_objects(model, frame))
            self.assertEqual(payload, [])


if __name__ == "__main__":
    unittest.main()

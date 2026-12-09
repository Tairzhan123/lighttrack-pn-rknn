"""Dependency-free unit tests for RV1106-ported tracking policies and A/B config."""

import math
from pathlib import Path
import unittest

from lighttrack_control.algorithms.tracking.box_filter import BoxFilter, PositionFilter
from lighttrack_control.algorithms.tracking.recovery_policy import (
    compute_peak_separation,
    local_recovery_tile,
    recovery_anchor_revisit,
    recovery_anchor_tile,
    recovery_spiral_cell,
    recovery_template_index,
    same_recovery_candidate,
    scale_aware_recovery_tile,
    scale_needs_confirmation,
)
from lighttrack_control.algorithms.tracking.template_memory import (
    TemplateMemory,
    admit_trusted_template,
    template_cosine_similarity,
    update_template_ema,
)
from lighttrack_control.config import AppConfig, TrackerPolicyConfig

ROOT = Path(__file__).resolve().parent.parent


class BoxFilterTests(unittest.TestCase):
    def test_joseph_covariance_stays_positive_semidefinite(self):
        pf = PositionFilter(acceleration_std=80.0)
        pf.reset(100.0)
        for step in range(1, 200):
            meas = 100.0 + step * 2.0 + (200.0 if step == 50 else 0.0)
            pf.correct(meas, dt=1.0 / 30.0, variance=0.25)
            snap = pf.snapshot()
            self.assertGreaterEqual(snap.p00, 0.0)
            self.assertGreater(snap.p11, 0.0)
            self.assertGreaterEqual(snap.p00 * snap.p11 + 1e-9, snap.p01 * snap.p01)

    def test_predict_extrapolates_center_only_not_scale(self):
        bf = BoxFilter()
        bf.reset(100.0, 200.0, 50.0, 40.0)
        for i in range(1, 10):
            bf.correct(
                100.0 + 10.0 * i,
                200.0 - 5.0 * i,
                50.0 * (1.03 ** i),
                40.0 * (1.03 ** i),
                dt=0.1,
                center_variance=2.0,
                log_size_variance=0.002,
            )
        # Log-size velocity is non-zero, yet predict(dt) must hold scale constant!
        self.assertNotAlmostEqual(bf.log_width.velocity, 0.0, places=3)
        est_now = bf.predict(0.0)
        est_future = bf.predict(0.2)
        self.assertGreater(est_future.x, est_now.x)
        self.assertLess(est_future.y, est_now.y)
        self.assertAlmostEqual(est_future.width, est_now.width, places=9)
        self.assertAlmostEqual(est_future.height, est_now.height, places=9)

    def test_robust_correction_dampens_single_scale_outlier(self):
        bf = BoxFilter()
        bf.reset(300.0, 200.0, 100.0, 100.0)
        for _ in range(10):
            bf.correct(300.0, 200.0, 100.0, 100.0, dt=1.0 / 30.0, center_variance=2.0, log_size_variance=0.002)
        # Sudden 2.5x scale eruption on a single frame must be strongly suppressed.
        est = bf.correct(300.0, 200.0, 250.0, 250.0, dt=1.0 / 30.0, center_variance=2.0, log_size_variance=0.002)
        self.assertLess(est.width, 130.0)
        self.assertLess(est.height, 130.0)
        self.assertGreater(bf.log_width.last_correction.variance, 0.002)

    def test_egomotion_shift_moves_center_and_inflates_variance(self):
        bf = BoxFilter()
        bf.reset(100.0, 100.0, 60.0, 60.0)
        p00_before = bf.x.p00
        bf.apply_egomotion_shift(15.0, -8.0)
        self.assertAlmostEqual(bf.x.position, 115.0)
        self.assertAlmostEqual(bf.y.position, 92.0)
        self.assertGreater(bf.x.p00, p00_before)


class TemplateMemoryTests(unittest.TestCase):
    def test_cosine_similarity_and_ema_preserve_immutable_anchor(self):
        anchor = [1.0, 0.0, 0.0, 0.0]
        mem = TemplateMemory(
            ema_alpha=0.1,
            min_stable_streak=3,
            min_update_interval=5,
            min_anchor_similarity=0.40,
        )
        mem.reset(anchor)
        anchor_copy = list(mem.anchor)

        # Needs 3 consecutive stable frames
        self.assertFalse(mem.should_capture(1, True))
        self.assertFalse(mem.should_capture(2, True))
        self.assertTrue(mem.should_capture(3, True))

        # Identical duplicate (sim == 1.0 >= 0.995) is skipped
        ok_dup, sim_dup = mem.try_update_adaptive([1.0, 0.0, 0.0, 0.0], frame_index=3)
        self.assertFalse(ok_dup)
        self.assertAlmostEqual(sim_dup, 1.0)
        self.assertIsNone(mem.adaptive)

        # Dissimilar distractor (sim == 0.0 < 0.25) is rejected
        ok_bad, sim_bad = mem.try_update_adaptive([0.0, 1.0, 0.0, 0.0], frame_index=4)
        self.assertFalse(ok_bad)
        self.assertAlmostEqual(sim_bad, 0.0)

        # Valid gradual appearance change is admitted into adaptive EMA without mutating anchor
        obs = [0.9, 0.4, 0.0, 0.0]
        ok_good, sim_good = mem.try_update_adaptive(obs, frame_index=5)
        self.assertTrue(ok_good)
        self.assertGreater(sim_good, 0.8)
        self.assertEqual(mem.anchor, anchor_copy)
        self.assertEqual(mem.adapted_count, 1)

        # Second EMA update blends smoothly
        obs2 = [0.8, 0.6, 0.0, 0.0]
        ok2, _ = mem.try_update_adaptive(obs2, frame_index=12)
        self.assertTrue(ok2)
        self.assertEqual(mem.anchor, anchor_copy)
        self.assertAlmostEqual(mem.adaptive[0], 0.9 + 0.1 * (0.8 - 0.9), places=6)

        # Recovery candidate verification checks against immutable Init anchor
        passed, sim_ok = mem.verify_recovery_candidate([0.7, 0.5, 0.0, 0.0])
        self.assertTrue(passed)
        self.assertGreaterEqual(sim_ok, 0.40)

        rejected, sim_no = mem.verify_recovery_candidate([0.1, 0.99, 0.0, 0.0])
        self.assertFalse(rejected)
        self.assertLess(sim_no, 0.40)

    def test_invalid_inputs_handled_safely(self):
        self.assertEqual(template_cosine_similarity([], []), -1.0)
        self.assertEqual(template_cosine_similarity([0.0, 0.0], [1.0, 0.0]), -1.0)
        self.assertEqual(template_cosine_similarity([float("nan")], [1.0]), -1.0)
        self.assertFalse(admit_trusted_template(float("nan"), 0.5))
        self.assertIsNone(update_template_ema(None, [float("inf")], alpha=0.05))
        self.assertIsNone(update_template_ema(None, [1.0], alpha=0.0))


class RecoveryPolicyTests(unittest.TestCase):
    def test_peak_separation_fixes_rv1106_sentinel_bug(self):
        # 3x3 map around center (1, 1) has ZERO cells outside +-2:
        # RV1106 had alternative=-1.0 so separation became 0.8 - (-1.0) = 1.8 (> 1.0)!
        tiny = [[0.8, 0.8, 0.8], [0.8, 0.8, 0.8], [0.8, 0.8, 0.8]]
        sep, alt, found = compute_peak_separation(tiny, 1, 1, exclude_radius=2)
        self.assertFalse(found)
        self.assertEqual(alt, 0.0)
        self.assertLessEqual(sep, 1.0)
        self.assertAlmostEqual(sep, 0.8)

        # Flat covered-lens 16x16 map -> separation MUST be 0.0
        flat = [[0.85] * 16 for _ in range(16)]
        sep_flat, alt_flat, found_flat = compute_peak_separation(flat, 8, 8)
        self.assertTrue(found_flat)
        self.assertAlmostEqual(alt_flat, 0.85)
        self.assertAlmostEqual(sep_flat, 0.0)

        # Sharp distinct peak -> high separation
        sharp = [[0.05] * 16 for _ in range(16)]
        sharp[8][8] = 0.95
        sep_sharp, alt_sharp, found_sharp = compute_peak_separation(sharp, 8, 8)
        self.assertTrue(found_sharp)
        self.assertAlmostEqual(alt_sharp, 0.05)
        self.assertAlmostEqual(sep_sharp, 0.90)

    def test_spiral_cell_visits_every_grid_cell_uniquely(self):
        cols, rows = 5, 4
        visited = [recovery_spiral_cell(cols, rows, 2, 1, seq) for seq in range(cols * rows)]
        self.assertEqual(visited[0], (2, 1))
        self.assertEqual(len(set(visited)), cols * rows)
        for c, r in visited:
            self.assertTrue(0 <= c < cols and 0 <= r < rows)

    def test_scale_aware_and_local_recovery_tiles(self):
        t0 = scale_aware_recovery_tile(1280, 720, 80.0, 60.0, 0, origin_x=640.0, origin_y=360.0)
        self.assertGreater(t0.tile_count, 1)
        self.assertGreater(t0.side, 96)
        sides = {
            scale_aware_recovery_tile(1280, 720, 80.0, 60.0, i, origin_x=640.0, origin_y=360.0).side
            for i in range(t0.tile_count)
        }
        # All 3 scales (1.0, 1.6, 0.7) are distinct at 80x60 on 1280x720
        self.assertEqual(len(sides), 3)

        # Huge object clamps all factors to max(w, h) and deduplicates identical sides
        t_big = scale_aware_recovery_tile(320, 240, 300.0, 220.0, 0)
        self.assertEqual(t_big.tile_count, 1)
        self.assertEqual(t_big.side, 320)

        # Local 5x5 spiral starts on anchor and spans 25 tiles
        lt0 = local_recovery_tile(1280, 720, 80.0, 60.0, 0, anchor_x=500.0, anchor_y=300.0)
        self.assertEqual(lt0.tile_count, 25)
        self.assertAlmostEqual(lt0.center_x, 500.0)
        self.assertAlmostEqual(lt0.center_y, 300.0)

        # Anchor tile and periodic revisit helpers
        at = recovery_anchor_tile(1280, 720, 80.0, 60.0, origin_x=420.0, origin_y=210.0)
        self.assertAlmostEqual(at.center_x, 420.0)
        self.assertAlmostEqual(at.center_y, 210.0)
        self.assertTrue(recovery_anchor_revisit(0))
        self.assertFalse(recovery_anchor_revisit(3))
        self.assertTrue(recovery_anchor_revisit(5))
        self.assertEqual(recovery_template_index(0, 10, 1), 0)
        self.assertEqual(recovery_template_index(9, 10, 1), 0)
        self.assertEqual(recovery_template_index(10, 10, 1), 1)
        self.assertEqual(recovery_template_index(20, 10, 1), 0)

    def test_scale_and_candidate_consistency_helpers(self):
        self.assertFalse(scale_needs_confirmation(110.0, 100.0, 100.0, 100.0, 1.20))
        self.assertTrue(scale_needs_confirmation(125.0, 100.0, 100.0, 100.0, 1.20))
        self.assertTrue(scale_needs_confirmation(80.0, 100.0, 100.0, 100.0, 1.20))
        self.assertTrue(same_recovery_candidate(210.0, 205.0, 82.0, 78.0, 200.0, 200.0, 80.0, 80.0))
        self.assertFalse(same_recovery_candidate(400.0, 200.0, 80.0, 80.0, 200.0, 200.0, 80.0, 80.0))
        self.assertFalse(same_recovery_candidate(200.0, 200.0, 160.0, 80.0, 200.0, 200.0, 80.0, 80.0))


class TrackerPolicyConfigTests(unittest.TestCase):
    def test_runtime_configs_load_with_tracker_policy(self):
        for name in ("runtime.rk3588.json", "runtime.rk3576.json", "runtime.example.json"):
            cfg = AppConfig.load(ROOT / "configs" / name)
            self.assertTrue(cfg.tracker_policy.peak_separation_enabled)
            self.assertTrue(cfg.tracker_policy.template_memory_enabled)
            self.assertTrue(cfg.tracker_policy.log_box_filter_enabled)
            self.assertTrue(cfg.tracker_policy.spiral_recovery_enabled)
            self.assertGreaterEqual(
                cfg.tracker_policy.ambiguous_peak_separation,
                cfg.tracker_policy.min_peak_separation,
            )

    def test_invalid_tracker_policy_rejected(self):
        with self.assertRaises(ValueError):
            AppConfig(
                tracker_policy=TrackerPolicyConfig(
                    min_peak_separation=0.50,
                    ambiguous_peak_separation=0.40,
                )
            ).validate()
        with self.assertRaises(ValueError):
            AppConfig(
                tracker_policy=TrackerPolicyConfig(template_ema_alpha=0.0)
            ).validate()
        with self.assertRaises(ValueError):
            AppConfig(
                tracker_policy=TrackerPolicyConfig(scale_jump_ratio=1.0)
            ).validate()
        with self.assertRaises(ValueError):
            AppConfig(
                tracker_policy=TrackerPolicyConfig(reacquisition_confirmations=0)
            ).validate()


if __name__ == "__main__":
    unittest.main()

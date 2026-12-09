"""Tests for configuration validation, CLI --check, and zero-OpenCV core compliance."""

import importlib
import importlib.abc
import json
from pathlib import Path
import sys
import tempfile
import unittest

from lighttrack_control import cli
from lighttrack_control.config import AppConfig


class _BlockOpenCV(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "cv2" or fullname.startswith("cv2."):
            raise RuntimeError("OpenCV (cv2) is forbidden in lighttrack_control")
        return None


class ConfigAndCliTests(unittest.TestCase):
    def _write_config(self, root, overrides=None):
        cfg = {
            "camera": {"device": 33, "width": 1920, "height": 1080, "fps": 60},
            "video": {"width": 1280, "height": 720},
            "image_processing": {"backend": "cpu", "allow_cpu_fallback": True},
            "recording": {"enabled": True, "path": "out/test.mp4", "codec": "h264"},
            "preview": {"enabled": True, "host": "127.0.0.1", "port": 17833, "jpeg_quality": 78},
            "models": {
                "tracker_template": "z.rknn",
                "tracker_search": "x.rknn",
                "detector": "det.rknn",
                "calibration": "cam.yaml",
            },
        }
        if overrides:
            for key, value in overrides.items():
                if isinstance(value, dict) and isinstance(cfg.get(key), dict):
                    cfg[key].update(value)
                else:
                    cfg[key] = value
        cfg_path = root / "runtime.json"
        cfg_path.write_text(json.dumps(cfg))
        return cfg_path

    def test_relative_paths_and_cli_check_pass_when_assets_exist(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("z.rknn", "x.rknn", "det.rknn", "cam.yaml"):
                (root / name).write_bytes(b"stub")
            cfg_path = self._write_config(root)

            config = AppConfig.load(cfg_path)
            self.assertEqual(config.models.tracker_template, str(root.resolve() / "z.rknn"))
            self.assertEqual(config.recording.path, str(root.resolve() / "out" / "test.mp4"))
            self.assertEqual(config.missing_assets(), [])
            self.assertEqual(cli.main(["--config", str(cfg_path), "--check"]), 0)

    def test_cli_check_fails_when_assets_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = self._write_config(Path(tmp))
            self.assertEqual(cli.main(["--config", str(cfg_path), "--check"]), 1)

    def test_rejects_opencv_backend(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = self._write_config(Path(tmp), {"image_processing": {"backend": "opencv"}})
            with self.assertRaises(ValueError):
                AppConfig.load(cfg_path)

    def test_validates_recording_and_preview_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bad_ext = self._write_config(root, {"recording": {"enabled": True, "path": "clip.avi"}})
            with self.assertRaises(ValueError):
                AppConfig.load(bad_ext)

            bad_codec = self._write_config(root, {"recording": {"enabled": True, "path": "clip.mp4", "codec": "vp9"}})
            with self.assertRaises(ValueError):
                AppConfig.load(bad_codec)

            bad_quality = self._write_config(root, {"preview": {"enabled": True, "jpeg_quality": 100}})
            with self.assertRaises(ValueError):
                AppConfig.load(bad_quality)

            bad_port = self._write_config(root, {"preview": {"enabled": True, "port": 0}})
            with self.assertRaises(ValueError):
                AppConfig.load(bad_port)

    def test_accepts_video_file_path_for_camera_device(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = self._write_config(Path(tmp), {"camera": {"device": "/tmp/sample.mp4"}})
            config = AppConfig.load(cfg_path)
            self.assertEqual(config.camera.device, "/tmp/sample.mp4")

    def test_rk3576_hardware_validation_and_profiles(self):
        repo_root = Path(__file__).resolve().parent.parent
        cfg_3588 = AppConfig.load(repo_root / "configs" / "runtime.rk3588.json")
        self.assertEqual(cfg_3588.hardware.platform, "rk3588")
        self.assertEqual(cfg_3588.hardware.detector_tpes, 3)

        cfg_3576 = AppConfig.load(repo_root / "configs" / "runtime.rk3576.json")
        self.assertEqual(cfg_3576.hardware.platform, "rk3576")
        self.assertEqual(cfg_3576.hardware.tracker_z_core_mask, "NPU_CORE_1")
        self.assertEqual(cfg_3576.hardware.tracker_x_core_mask, "NPU_CORE_0")
        self.assertEqual(cfg_3576.hardware.detector_tpes, 2)
        self.assertEqual(cfg_3576.camera.pixel_format, "NV12")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # RK3576 has only 2 NPU cores -> NPU_CORE_2 must be rejected
            bad_core = self._write_config(
                root,
                {"hardware": {"platform": "rk3576", "tracker_z_core_mask": "NPU_CORE_2"}},
            )
            with self.assertRaises(ValueError):
                AppConfig.load(bad_core)

            # RK3576 RGA2 max dimension is 4096
            bad_rga2 = self._write_config(
                root,
                {
                    "hardware": {"platform": "rk3576"},
                    "image_processing": {"backend": "rga"},
                    "camera": {"width": 4098, "height": 2160, "pixel_format": "NV12"},
                },
            )
            with self.assertRaises(ValueError):
                AppConfig.load(bad_rga2)

            # UDP RTP input URI is accepted
            udp_cfg = self._write_config(
                root,
                {"camera": {"device": "udp://0.0.0.0:5600?codec=h264", "pixel_format": "NV12"}},
            )
            loaded = AppConfig.load(udp_cfg)
            self.assertEqual(loaded.camera.device, "udp://0.0.0.0:5600?codec=h264")

    def test_core_modules_import_without_opencv(self):
        blocker = _BlockOpenCV()
        sys.meta_path.insert(0, blocker)
        try:
            modules = [
                "lighttrack_control.config",
                "lighttrack_control.cli",
                "lighttrack_control.bootstrap",
                "lighttrack_control.domain.events",
                "lighttrack_control.domain.states",
                "lighttrack_control.domain.validation",
                "lighttrack_control.domain.geometry",
                "lighttrack_control.algorithms.guidance_law",
                "lighttrack_control.application.state_manager",
                "lighttrack_control.application.stream_manager",
                "lighttrack_control.application.roi",
                "lighttrack_control.application.controller",
                "lighttrack_control.application.guidance",
                "lighttrack_control.infrastructure.event_bus",
                "lighttrack_control.infrastructure.image_ops",
                "lighttrack_control.infrastructure.mjpeg_preview",
                "lighttrack_control.infrastructure.profiling",
                "lighttrack_control.infrastructure.inference.rknn_runtime",
                "lighttrack_control.infrastructure.inference.rknn_pool",
                "lighttrack_control.experimental.tracker_guard",
            ]
            for mod_name in modules:
                importlib.import_module(mod_name)
        finally:
            sys.meta_path.remove(blocker)


if __name__ == "__main__":
    unittest.main()

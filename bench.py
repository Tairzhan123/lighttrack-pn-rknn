"""Verify the on-device overlay against a moving reference and known edges."""

import argparse
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from skimage.transform import ProjectiveTransform

from video import VideoInput, VideoOutput


STAGE_FRAMES = 24
TOTAL_FRAMES = 4 * STAGE_FRAMES
SIZE = 448
BACKGROUND = (60, 80, 115)
QUADS = {
    1: np.array(((38, 59), (235, 40), (245, 219), (59, 234))),
    2: np.array(((188, 102), (384, 126), (363, 318), (175, 288))),
}


def test(input_path, output, reference, model):
    with Image.open(reference) as image:
        rgb = image.convert("RGB")
    assert rgb.size == (224, 224)
    assert not input_path.exists() and not output.exists(), "Use a new test directory"
    canonical = np.array(((0, 0), (223, 0), (223, 223), (0, 223)))
    projected = {}
    for stage, quad in QUADS.items():
        source_mapping = ProjectiveTransform()
        assert source_mapping.estimate(quad, canonical)
        parameters = source_mapping.params / source_mapping.params[2, 2]
        projected[stage] = rgb.transform(
            (SIZE, SIZE), Image.Transform.PERSPECTIVE, tuple(parameters.ravel()[:8]),
            Image.Resampling.BILINEAR, fillcolor=BACKGROUND,
        )
    with VideoOutput(input_path, SIZE, SIZE) as writer:
        for index in range(TOTAL_FRAMES):
            stage = index // STAGE_FRAMES
            frame = (projected[stage].copy() if stage in projected
                     else Image.new("RGB", (SIZE, SIZE), BACKGROUND))
            left = 50 + index * 3
            ImageDraw.Draw(frame).rectangle((left, 350, left + 5, 365), fill=(240, 240, 240))
            pts = index * 1_000_000_000 // 24
            writer.write(frame, pts, 1_000_000_000 // 24)
    subprocess.run([
        sys.executable, str(Path(__file__).with_name("preview.py")),
        "--input", str(input_path), "--output", str(output),
        "--reference", str(reference), "--model", str(model),
    ], check=True)
    verify(output)


def verify(output):
    expected_edges = {}
    for stage, quad in QUADS.items():
        mask = Image.new("L", (SIZE, SIZE))
        points = [tuple(point) for point in quad]
        ImageDraw.Draw(mask).line(points + points[:1], fill=1)
        expected_edges[stage] = np.asarray(mask) == 1

    count = 0
    coverages = []
    timestamp = -1
    with VideoInput(output) as capture:
        while (sample := capture.read()) is not None:
            frame, pts, _ = sample
            assert pts > timestamp, f"Non-increasing timestamp at frame {count + 1}"
            timestamp = pts
            stage = count // STAGE_FRAMES
            pixels = np.asarray(frame, dtype=np.int16)
            red, green, blue = pixels.transpose(2, 0, 1)
            outline = (green > 140) & (green - red > 65) & (green - blue > 65)
            if stage in expected_edges:
                near_outline = Image.fromarray(outline.astype(np.uint8)).filter(ImageFilter.MaxFilter(9))
                coverage = np.asarray(near_outline)[expected_edges[stage]].mean()
                assert coverage >= 0.90, f"Frame {count + 1}: only {coverage:.0%} within 4 px"
                coverages.append(coverage)
            else:
                assert not outline.any(), f"Unexpected overlay in frame {count + 1}"
            if stage == 3:
                bright = pixels[352:363, 45:350].mean(axis=2) > 175
                expected_x = 50 + count * 3 - 45
                assert bright[:, expected_x:expected_x + 6].any(), f"Frozen frame {count + 1}"
            count += 1
    assert count == TOTAL_FRAMES, f"Expected {TOTAL_FRAMES} frames, decoded {count}"
    print(f"Verified {count} frames; minimum edge coverage within 4 px: {min(coverages):.1%}; "
          f"{STAGE_FRAMES} advancing frames without an overlay after loss.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=Path("reference.jpg"))
    parser.add_argument("--model", type=Path, default=Path("../mobilenet_v1.rknn"))
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.verify is not None:
        verify(args.verify)
    else:
        test(Path("bench-input.mp4"), Path("bench-overlay.mp4"), args.reference, args.model)

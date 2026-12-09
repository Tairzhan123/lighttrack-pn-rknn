"""Local outline of a reference photograph, verified on the RK3588 NPU."""

import argparse
from contextlib import ExitStack
import math
import os
from pathlib import Path
import re
import time

import numpy as np
from PIL import Image, ImageDraw
from rknnlite.api import RKNNLite
from scipy.spatial import ConvexHull, QhullError
from skimage.feature import SIFT, match_descriptors
from skimage.measure import ransac
from skimage.transform import ProjectiveTransform

from video import VideoInput, VideoOutput


INPUT_SIZE = (224, 224)
BOX_COLOR = (40, 235, 40)


def predict(runtime, frame):
    if frame.size != INPUT_SIZE:
        frame = frame.resize(INPUT_SIZE, Image.Resampling.BOX)
    tensor = np.asarray(frame)[None, ...]
    outputs = runtime.inference(inputs=[tensor])
    if not outputs or outputs[0].size != 1001 or not np.isfinite(outputs[0]).all():
        raise RuntimeError("Expected the 1001-class RK3588 MobileNet v1 model")
    return outputs[0].ravel()


class ReferenceOverlay:
    def __init__(self, reference):
        self.features = SIFT(upsampling=1, n_octaves=4)
        reference_points, reference_descriptors = self.extract_features(reference)
        if len(reference_points) < 12:
            raise ValueError("Reference image needs more visible detail")
        self.reference_points = reference_points.copy()
        self.reference_descriptors = reference_descriptors.copy()
        width, height = reference.size
        self.corners = np.array([[0, 0], [width - 1, 0],
                                 [width - 1, height - 1], [0, height - 1]])
        self.minimum_coverage = width * height * 0.05
        self.crop_to_reference = np.diag([(width - 1) / (INPUT_SIZE[0] - 1),
                                          (height - 1) / (INPUT_SIZE[1] - 1), 1.0])

    def extract_features(self, image):
        gray = np.asarray(image.convert("L"), dtype=np.float32) / 255
        try:
            self.features.detect_and_extract(gray)
        except RuntimeError:
            return np.empty((0, 2)), None
        return self.features.positions[:, ::-1], self.features.descriptors

    def draw(self, frame, runtime, reference_class, threshold):
        points, descriptors = self.extract_features(frame)
        if len(points) < 12:
            return False
        matches = match_descriptors(self.reference_descriptors, descriptors, max_ratio=0.75)
        if len(matches) < 12:
            return False
        source = self.reference_points[matches[:, 0]]
        destination = points[matches[:, 1]]
        model, inliers = ransac((source, destination), ProjectiveTransform, min_samples=4,
                                residual_threshold=3.0, max_trials=160, rng=0)
        if model is None or inliers.sum() < 10 or inliers.mean() < 0.55:
            return False
        try:
            if ConvexHull(source[inliers]).volume < self.minimum_coverage:
                return False
        except QhullError:
            return False
        boundary = model(self.corners)
        if not self.valid_boundary(boundary, frame.size):
            return False
        crop_to_frame = model.params @ self.crop_to_reference
        scale = crop_to_frame[2, 2]
        if not np.isfinite(crop_to_frame).all() or abs(scale) < 1e-12:
            return False
        coefficients = tuple((crop_to_frame / scale).ravel()[:8])
        crop = frame.transform(INPUT_SIZE, Image.Transform.PERSPECTIVE,
                               coefficients, Image.Resampling.BILINEAR)
        scores = predict(runtime, crop)
        if int(scores.argmax()) != reference_class or scores[reference_class] < threshold:
            return False
        corners = [tuple(point) for point in np.rint(boundary).astype(int)]
        ImageDraw.Draw(frame).line(corners + corners[:1], fill=BOX_COLOR, width=3, joint="curve")
        return True

    @staticmethod
    def valid_boundary(boundary, size):
        if (not np.isfinite(boundary).all() or (boundary < -3).any()
                or (boundary > np.asarray(size) + 2).any()):
            return False
        following = np.roll(boundary, -1, axis=0)
        area = abs(np.sum(boundary[:, 0] * following[:, 1] - boundary[:, 1] * following[:, 0])) / 2
        edges = following - boundary
        next_edges = np.roll(edges, -1, axis=0)
        turns = edges[:, 0] * next_edges[:, 1] - edges[:, 1] * next_edges[:, 0]
        return area >= 1600 and ((turns > 0).all() or (turns < 0).all())


def run(args):
    input_path = args.input
    camera = re.fullmatch(r"/dev/video[0-9]+", str(input_path)) is not None
    if not input_path.is_file() and not (camera and input_path.is_char_device()):
        raise ValueError("Input must be a local video file or a V4L2 camera")
    if args.output and (args.output.suffix.lower() != ".mp4" or args.output.exists()):
        raise ValueError("Output must be a new .mp4 file")
    if args.show and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        raise ValueError("Local display unavailable; use --output")
    with Image.open(args.reference) as image:
        reference = image.convert("RGB")
    overlay = ReferenceOverlay(reference)

    runtime = RKNNLite()
    try:
        if runtime.load_rknn(str(args.model)) != 0 or runtime.init_runtime() != 0:
            raise RuntimeError("Could not start the RKNN model")
        reference_scores = predict(runtime, reference)
        reference_class = int(reference_scores.argmax())
        if reference_scores[reference_class] < args.threshold:
            raise ValueError("The reference image does not meet the confidence threshold")
        process_video(args, runtime, overlay, reference_class, camera)
    finally:
        runtime.release()


def process_video(args, runtime, overlay, reference_class, camera):
    frames = matches = 0
    previously_visible = False
    with VideoInput(args.input, camera=camera) as capture, ExitStack() as outputs:
        writer = None
        started = time.monotonic()
        try:
            while args.max_frames is None or frames < args.max_frames:
                if args.seconds is not None and time.monotonic() - started >= args.seconds:
                    break
                sample = capture.read()
                if sample is None:
                    if camera:
                        raise OSError("Video source stopped delivering frames")
                    break
                frame, pts, duration = sample
                if args.width and frame.width != args.width:
                    height = max(2, round(frame.height * args.width / frame.width / 2) * 2)
                    frame = frame.resize((args.width, height), Image.Resampling.BOX)
                width, height = frame.size
                if min(height, width) < 64 or height % 2 or width % 2:
                    raise ValueError("Video requires even dimensions of at least 64 pixels")
                visible = overlay.draw(frame, runtime, reference_class, args.threshold)
                if visible != previously_visible:
                    status = "visible" if visible else "lost"
                    print(f"reference={status} frame={frames + 1} elapsed_s={time.monotonic() - started:.2f}",
                          flush=True)
                    previously_visible = visible
                matches += visible
                if writer is None:
                    writer = outputs.enter_context(VideoOutput(args.output, width, height, show=args.show))
                writer.write(frame, pts, duration)
                frames += 1
        except KeyboardInterrupt:
            pass
        if frames == 0:
            raise OSError("Video source did not deliver any frames")
    print(f"frames={frames} frames_with_overlay={matches} elapsed_s={time.monotonic() - started:.2f}",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", type=Path, help="Write a local H.264 MP4")
    parser.add_argument("--show", action="store_true", help="Use the local graphical display")
    parser.add_argument("--width", type=int, help="Resize while preserving aspect ratio")
    parser.add_argument("--threshold", type=float, default=0.60)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--seconds", type=float, help="Limit wall-clock processing time")
    args = parser.parse_args()
    if not args.output and not args.show:
        parser.error("choose --output, --show, or both")
    if not 0 < args.threshold <= 1:
        parser.error("--threshold must be in (0, 1]")
    if args.width is not None and (args.width < 64 or args.width % 2):
        parser.error("--width must be even and at least 64")
    if args.max_frames is not None and args.max_frames <= 0:
        parser.error("--max-frames must be positive")
    if args.seconds is not None and (not math.isfinite(args.seconds) or args.seconds <= 0):
        parser.error("--seconds must be a positive finite number")
    try:
        run(args)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()

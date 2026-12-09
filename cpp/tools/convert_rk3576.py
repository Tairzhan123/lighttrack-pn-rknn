#!/usr/bin/env python3
"""Compile LightTrack ONNX graphs to RK3576 .rknn models (FP16 or INT8 w8a8) via rknn-toolkit2."""

import argparse
from pathlib import Path
import tempfile

import cv2
import numpy as np
import onnx
from onnx import shape_inference
import onnxruntime as ort
from rknn.api import RKNN

# ImageNet RGB mean/std scaled to [0, 255] matching LightTrack ONNX preprocessing.
RGB_MEAN = [123.675, 116.28, 103.53]
RGB_STD = [58.395, 57.12, 57.375]
MEAN_01 = np.asarray((0.485, 0.456, 0.406), dtype=np.float32).reshape(1, 1, 3)
STD_01 = np.asarray((0.229, 0.224, 0.225), dtype=np.float32).reshape(1, 1, 3)


def inspect_onnx(path: Path) -> None:
    model = onnx.load(str(path))
    print(f"=== {path.name} ===")
    for inp in model.graph.input:
        dims = [d.dim_value or d.dim_param for d in inp.type.tensor_type.shape.dim]
        print(f"  IN  {inp.name}: {dims}")
    for out in model.graph.output:
        dims = [d.dim_value or d.dim_param for d in out.type.tensor_type.shape.dim]
        print(f"  OUT {out.name}: {dims}")


def prepare_update_onnx(src_path: Path, search_size: int, work_dir: Path) -> tuple[Path, list[list[int]]]:
    model = onnx.load(str(src_path))
    tpl_dims = [d.dim_value for d in model.graph.input[0].type.tensor_type.shape.dim]
    img_dims = model.graph.input[1].type.tensor_type.shape.dim
    cur_h = img_dims[2].dim_value
    cur_w = img_dims[3].dim_value

    if cur_h != search_size or cur_w != search_size:
        img_dims[2].dim_value = search_size
        img_dims[3].dim_value = search_size
        del model.graph.value_info[:]
        score_cells = search_size // 16
        for output, channels in zip(model.graph.output, (1, 4)):
            dims = output.type.tensor_type.shape.dim
            for dim, value in zip(dims, (1, channels, score_cells, score_cells)):
                dim.dim_value = value
        model = shape_inference.infer_shapes(model, strict_mode=True)
        onnx.checker.check_model(model)

    out_onnx = work_dir / f"lighttrack_update_{search_size}.onnx"
    onnx.save(model, str(out_onnx))
    return out_onnx, [tpl_dims, [1, 3, search_size, search_size]]


def crop_square_bgr(frame: np.ndarray, cx: float, cy: float, side: int, out_sz: int) -> np.ndarray:
    side = max(4, int(side))
    h, w = frame.shape[:2]
    x0 = int(round(cx - (side - 1) * 0.5))
    y0 = int(round(cy - (side - 1) * 0.5))
    mean_bgr = tuple(int(round(v)) for v in frame.mean(axis=(0, 1)))
    left, top = max(0, -x0), max(0, -y0)
    right, bottom = max(0, x0 + side - w), max(0, y0 + side - h)
    if left or top or right or bottom:
        frame = cv2.copyMakeBorder(frame, top, bottom, left, right, cv2.BORDER_CONSTANT, value=mean_bgr)
        x0 += left
        y0 += top
    patch = frame[y0 : y0 + side, x0 : x0 + side]
    return cv2.resize(patch, (out_sz, out_sz), interpolation=cv2.INTER_LINEAR)


def bgr_to_nchw_norm(bgr: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = (rgb - MEAN_01) / STD_01
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None, ...], dtype=np.float32)


def make_synthetic_frame(rng: np.random.Generator, w: int = 640, h: int = 480) -> tuple[np.ndarray, float, float, float, float]:
    bg = rng.integers(30, 180, size=(h, w, 3), dtype=np.uint8)
    bg = cv2.GaussianBlur(bg, (9, 9), 0)
    bw = float(rng.integers(48, 130))
    bh = float(rng.integers(48, 130))
    cx = float(rng.integers(int(bw), w - int(bw)))
    cy = float(rng.integers(int(bh), h - int(bh)))
    x0, y0 = int(cx - bw * 0.5), int(cy - bh * 0.5)
    x1, y1 = int(cx + bw * 0.5), int(cy + bh * 0.5)
    c1 = tuple(int(v) for v in rng.integers(20, 240, size=3))
    c2 = tuple(int(v) for v in rng.integers(20, 240, size=3))
    cv2.rectangle(bg, (x0, y0), (x1, y1), c1, -1)
    cv2.rectangle(bg, (x0 + int(bw * 0.2), y0 + int(bh * 0.2)), (x1 - int(bw * 0.2), y1 - int(bh * 0.2)), c2, -1)
    return bg, cx, cy, bw, bh


def build_calibration_dataset(
    init_onnx: Path,
    calib_video: Path | None,
    work_dir: Path,
    *,
    template_size: int,
    search_size: int,
    num_samples: int = 64,
) -> tuple[Path, Path]:
    rng = np.random.default_rng(20261127)
    frames: list[np.ndarray] = []
    if calib_video is not None and calib_video.is_file():
        cap = cv2.VideoCapture(str(calib_video))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        step = max(1, total // max(1, num_samples)) if total > 0 else 3
        idx = 0
        while len(frames) < num_samples:
            ok, frm = cap.read()
            if not ok:
                break
            if idx % step == 0:
                frames.append(frm)
            idx += 1
        cap.release()
        print(f"Loaded {len(frames)} calibration frames from {calib_video.name}")

    sess = ort.InferenceSession(str(init_onnx), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    init_list_path = work_dir / "calib_init.txt"
    upd_list_path = work_dir / "calib_update.txt"
    calib_dir = work_dir / "calib_data"
    calib_dir.mkdir(parents=True, exist_ok=True)

    with init_list_path.open("w") as f_init, upd_list_path.open("w") as f_upd:
        for i in range(num_samples):
            # Mix ~75% real video patches (selecting high-texture ROIs) + ~25% synthetic high-contrast objects
            if frames and (i % 4 != 3):
                frm = frames[i % len(frames)]
                fh, fw = frm.shape[:2]
                bw = float(rng.integers(max(36, fw // 10), max(64, fw // 3)))
                bh = float(rng.integers(max(36, fh // 10), max(64, fh // 3)))
                # Sample 6 candidates and pick the highest-contrast patch (avoids empty sky!)
                best_std = -1.0
                cx, cy = fw * 0.5, fh * 0.5
                for _ in range(6):
                    cand_x = float(rng.integers(int(bw * 0.6), max(int(bw * 0.6) + 1, fw - int(bw * 0.6))))
                    cand_y = float(rng.integers(int(bh * 0.6), max(int(bh * 0.6) + 1, fh - int(bh * 0.6))))
                    patch = frm[
                        max(0, int(cand_y - bh * 0.5)) : min(fh, int(cand_y + bh * 0.5)),
                        max(0, int(cand_x - bw * 0.5)) : min(fw, int(cand_x + bw * 0.5)),
                    ]
                    st = float(patch.std()) if patch.size else 0.0
                    if st > best_std:
                        best_std = st
                        cx, cy = cand_x, cand_y
                frm2 = frames[(i + 1) % len(frames)]
                dx = float(rng.uniform(-0.25, 0.25) * bw)
                dy = float(rng.uniform(-0.25, 0.25) * bh)
            else:
                frm, cx, cy, bw, bh = make_synthetic_frame(rng)
                frm2 = frm
                dx = float(rng.uniform(-0.25, 0.25) * bw)
                dy = float(rng.uniform(-0.25, 0.25) * bh)

            ctx = 0.5 * (bw + bh)
            s_z = int(round(np.sqrt((bw + ctx) * (bh + ctx))))
            s_x = int(round(s_z * (float(search_size) / float(template_size))))

            z_bgr = crop_square_bgr(frm, cx, cy, s_z, template_size)
            x_bgr = crop_square_bgr(frm2, cx + dx, cy + dy, s_x, search_size)

            feat = sess.run(None, {in_name: bgr_to_nchw_norm(z_bgr)})[0].astype(np.float32)

            z_path = calib_dir / f"z_{i:03d}.png"
            x_path = calib_dir / f"x_{i:03d}.png"
            feat_path = calib_dir / f"feat_{i:03d}.npy"
            cv2.imwrite(str(z_path), z_bgr)
            cv2.imwrite(str(x_path), x_bgr)
            np.save(str(feat_path), feat)

            f_init.write(f"{z_path}\n")
            f_upd.write(f"{feat_path} {x_path}\n")

    print(f"Generated {num_samples} INT8 calibration samples in {calib_dir}")
    return init_list_path, upd_list_path


def build_rknn(
    onnx_path: Path,
    out_rknn: Path,
    *,
    platform: str,
    input_size_list: list[list[int]],
    mean_values: list[list[float]],
    std_values: list[list[float]],
    quantize: bool = False,
    dataset: Path | None = None,
    quantized_algorithm: str = "normal",
) -> None:
    rknn = RKNN(verbose=False)
    try:
        cfg_kwargs = dict(
            target_platform=platform,
            optimization_level=3,
            mean_values=mean_values,
            std_values=std_values,
        )
        if quantize:
            cfg_kwargs["quantized_dtype"] = "w8a8"
            cfg_kwargs["quantized_algorithm"] = quantized_algorithm
        ret = rknn.config(**cfg_kwargs)
        if ret != 0:
            raise RuntimeError(f"rknn.config failed: {ret}")

        ret = rknn.load_onnx(model=str(onnx_path), input_size_list=input_size_list)
        if ret != 0:
            raise RuntimeError(f"rknn.load_onnx({onnx_path.name}) failed: {ret}")

        ret = rknn.build(do_quantization=quantize, dataset=(str(dataset) if quantize else None))
        if ret != 0:
            raise RuntimeError(f"rknn.build({onnx_path.name}) failed: {ret}")

        out_rknn.parent.mkdir(parents=True, exist_ok=True)
        ret = rknn.export_rknn(str(out_rknn))
        if ret != 0:
            raise RuntimeError(f"rknn.export_rknn({out_rknn}) failed: {ret}")
        print(f"OK: {out_rknn} ({out_rknn.stat().st_size / 1024 / 1024:.2f} MB)")
    finally:
        rknn.release()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init-onnx", type=Path, required=True)
    parser.add_argument("--update-onnx", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--platform", default="rk3576")
    parser.add_argument("--search-size", type=int, default=256)
    parser.add_argument("--quantize", action="store_true", help="Build INT8 (w8a8) quantized models")
    parser.add_argument("--calib-video", type=Path, default=None, help="Video file for INT8 calibration frames")
    parser.add_argument("--calib-samples", type=int, default=64)
    parser.add_argument("--quant-algo", default="normal", choices=("normal", "mmse", "kl_divergence"))
    args = parser.parse_args()

    inspect_onnx(args.init_onnx)
    inspect_onnx(args.update_onnx)

    init_model = onnx.load(str(args.init_onnx))
    init_dims = [d.dim_value for d in init_model.graph.input[0].type.tensor_type.shape.dim]
    tpl_size = int(init_dims[2])

    suffix = "_int8" if args.quantize else ""
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        upd_onnx, upd_shapes = prepare_update_onnx(args.update_onnx, args.search_size, work)
        inspect_onnx(upd_onnx)

        init_ds = upd_ds = None
        if args.quantize:
            init_ds, upd_ds = build_calibration_dataset(
                args.init_onnx,
                args.calib_video,
                work,
                template_size=tpl_size,
                search_size=args.search_size,
                num_samples=args.calib_samples,
            )

        build_rknn(
            args.init_onnx,
            args.out_dir / f"lighttrack_init_{args.platform}{suffix}.rknn",
            platform=args.platform,
            input_size_list=[init_dims],
            mean_values=[RGB_MEAN],
            std_values=[RGB_STD],
            quantize=args.quantize,
            dataset=init_ds,
            quantized_algorithm=args.quant_algo,
        )
        build_rknn(
            upd_onnx,
            args.out_dir / f"lighttrack_update_{args.platform}_{args.search_size}{suffix}.rknn",
            platform=args.platform,
            input_size_list=upd_shapes,
            mean_values=[[], RGB_MEAN],
            std_values=[[], RGB_STD],
            quantize=args.quantize,
            dataset=upd_ds,
            quantized_algorithm=args.quant_algo,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

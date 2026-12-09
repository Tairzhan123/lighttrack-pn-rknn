"""Build the Rockchip RGA + V4L2 C++ bridge directly on the RK3588 board."""

import argparse
from pathlib import Path
import shutil
import subprocess
import sys


def main(argv=None):
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=root / "lighttrack_control" / "infrastructure" / "native" / "rga_bridge.cpp",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=root / "build" / "liblighttrack_rga.so",
    )
    parser.add_argument("--cxx", default="g++")
    args = parser.parse_args(argv)

    if not args.source.is_file():
        parser.exit(1, f"Source not found: {args.source}\n")
    if shutil.which(args.cxx) is None:
        parser.exit(1, f"Compiler not found: {args.cxx}\n")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        args.cxx,
        "-O2",
        "-std=c++17",
        "-shared",
        "-fPIC",
        "-I/usr/include/rga",
        str(args.source),
        "-lrga",
        "-lpthread",
        "-o",
        str(args.output),
    ]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)
    print(f"Built {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

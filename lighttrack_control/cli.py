"""Command line entry point; --help and --check never open hardware."""

import argparse
import asyncio
import logging
import signal
from pathlib import Path

from lighttrack_control.config import AppConfig


async def _run_with_signals(config):
    from lighttrack_control.bootstrap import run_application

    loop = asyncio.get_running_loop()
    task = asyncio.current_task()
    stopping = False

    def terminate():
        nonlocal stopping
        if not stopping:
            stopping = True
            task.cancel()

    installed = False
    try:
        try:
            loop.add_signal_handler(signal.SIGTERM, terminate)
            installed = True
        except (NotImplementedError, RuntimeError):
            pass  # E.g. a platform without Unix event-loop signal support.
        try:
            await run_application(config)
        except asyncio.CancelledError:
            if not stopping:
                raise
        return 128 + signal.SIGTERM if stopping else 0
    finally:
        if installed:
            loop.remove_signal_handler(signal.SIGTERM)


def main(argv=None):
    parser = argparse.ArgumentParser(description="LightTrack object accompaniment")
    parser.add_argument("--config", default="configs/runtime.json", help="Path to runtime JSON")
    parser.add_argument("--check", action="store_true",
                        help="Check config, asset presence and package syntax without hardware")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    try:
        config = AppConfig.load(args.config)
        if args.check:
            errors = [f"Missing asset: {path}" for path in config.missing_assets()]
            for path in Path(__file__).parent.rglob("*.py"):
                if path.name.startswith("."):
                    continue
                try:
                    compile(path.read_text(encoding="utf-8"), str(path), "exec")
                except SyntaxError as exc:
                    errors.append(f"{path}:{exc.lineno}: {exc.msg}")
            for error in errors:
                print(error)
            if not errors:
                print("Configuration, asset presence and package syntax: OK")
            return 1 if errors else 0
        logging.getLogger(__name__).info('Runtime configuration: %s', Path(args.config).resolve())
        return asyncio.run(_run_with_signals(config))
    except (ValueError, OSError, ImportError) as exc:
        parser.exit(1, f"Startup failed: {exc}\n")
    except KeyboardInterrupt:
        return 130

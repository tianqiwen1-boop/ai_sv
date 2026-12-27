"""CLI for explicitly acknowledged one-shot provider canaries."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from app.config import load_config
from app.generator import ImageGenerator
from app.provider_canary import run_jimeng_canary, run_seedream_canary
from app.providers.base import ImageProvider
from app.storage import ImageStorage


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="One paid fixed-fixture provider submission; emits safe status only",
    )
    parser.add_argument("--acknowledge-billable-canary", action="store_true")
    parser.add_argument(
        "--fixture-file",
        type=Path,
        default=Path("/app/fixtures/FIXED_SYNTHETIC_SOURCE.png"),
    )
    parser.add_argument("--receipt-path", type=Path, required=True)
    parser.add_argument("--provider", choices=("jimeng", "seedream"), default="jimeng")
    parser.add_argument("--model-key")
    parser.add_argument("--mode", choices=("person", "cat", "dog"), default="cat")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if not args.acknowledge_billable_canary:
        print(json.dumps({"status": "BLOCKED", "errorCode": "CANARY_ACK_REQUIRED"}))
        return 2
    try:
        config = load_config()
        adapter = ImageGenerator(config)._get_provider_instance(args.provider)
        if args.provider == "seedream":
            storage = ImageStorage(config.storage)
            result = run_seedream_canary(
                config=config,
                adapter=adapter,
                storage=storage,
                fixture_file=args.fixture_file,
                receipt_path=args.receipt_path,
                model_key=args.model_key or "seedream-4-5",
                mode=args.mode,
            )
        else:
            storage = ImageStorage(config.storage)
            result = run_jimeng_canary(
                config=config,
                adapter=adapter,
                storage=storage,
                fixture_file=args.fixture_file,
                receipt_path=args.receipt_path,
                model_key=args.model_key or "jimeng-t2i-v40",
                mode=args.mode,
            )
    except Exception as exc:
        normalized = ImageProvider.normalize_error(exc)
        # Pre-claim errors are also deliberately generic. Never print argv,
        # paths, URLs, job ids, response payloads, or exception text.
        result = {"status": "FAILED", "errorCode": normalized["code"]}
    print(json.dumps(result, ensure_ascii=True, separators=(",", ":")))
    return 0 if result.get("status") == "SUCCEEDED" else 1


if __name__ == "__main__":
    sys.exit(main())

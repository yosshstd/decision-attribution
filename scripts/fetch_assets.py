#!/usr/bin/env python3
"""Download checksum-pinned model assets into the portable runtime cache."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download
from huggingface_hub.errors import HfHubHTTPError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = PROJECT_ROOT / "assets" / "manifest.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_valid(path: Path, asset: dict[str, Any]) -> bool:
    return (
        path.is_file()
        and path.stat().st_size == int(asset["bytes"])
        and sha256(path) == str(asset["sha256"])
    )


def load_manifest(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1:
        raise ValueError("unsupported asset manifest schema")
    return list(payload["assets"])


def select_assets(
    assets: list[dict[str, Any]],
    components: list[str] | None,
) -> list[dict[str, Any]]:
    if not components or "all" in components:
        return assets
    selected = set(components)
    unknown = selected - {str(asset["name"]) for asset in assets}
    if unknown:
        raise ValueError(f"unknown components: {', '.join(sorted(unknown))}")
    return [asset for asset in assets if asset["name"] in selected]


def download_asset(
    asset: dict[str, Any],
    *,
    home: Path,
    force: bool,
) -> dict[str, Any]:
    target = home / str(asset["destination"])
    if not force and is_valid(target, asset):
        return {"name": asset["name"], "path": str(target), "status": "cached"}

    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() or target.is_symlink():
        target.unlink()
    downloaded = Path(
        hf_hub_download(
            repo_id=str(asset["repo_id"]),
            filename=str(asset["filename"]),
            revision=str(asset["revision"]),
            local_dir=str(target.parent),
            token=os.environ.get("HF_TOKEN"),
        )
    )
    if downloaded != target:
        shutil.copy2(downloaded, target)
    if not is_valid(target, asset):
        actual_size = target.stat().st_size if target.exists() else 0
        actual_sha = sha256(target) if target.is_file() else "<missing>"
        raise RuntimeError(
            f"{asset['name']} verification failed: "
            f"expected {asset['bytes']} bytes / {asset['sha256']}, "
            f"observed {actual_size} bytes / {actual_sha}"
        )
    return {"name": asset["name"], "path": str(target), "status": "downloaded"}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument(
        "--home",
        type=Path,
        default=Path(
            os.environ.get(
                "DECISION_ATTRIBUTION_HOME",
                Path.home() / ".cache" / "decision-attribution",
            )
        ),
    )
    parser.add_argument(
        "--component",
        action="append",
        choices=["all", "model", "mmproj", "tokenizer", "decision_config"],
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    home = args.home.expanduser().resolve()
    assets = select_assets(load_manifest(args.manifest), args.component)
    if args.dry_run:
        for asset in assets:
            print(f"{asset['name']}: {home / asset['destination']}")
        return 0

    try:
        results = [
            download_asset(asset, home=home, force=args.force) for asset in assets
        ]
    except (HfHubHTTPError, OSError, RuntimeError, ValueError) as exc:
        print(f"asset download failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"home": str(home), "assets": results}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

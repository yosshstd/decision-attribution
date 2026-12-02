import json
import re
from pathlib import Path

MANIFEST = Path(__file__).resolve().parents[1] / "assets" / "manifest.json"


def test_asset_manifest_is_complete_and_pinned() -> None:
    payload = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assets = {asset["name"]: asset for asset in payload["assets"]}

    assert payload["schema_version"] == 1
    assert set(assets) == {"model", "mmproj", "tokenizer", "decision_config"}
    for asset in assets.values():
        assert asset["repo_id"]
        assert re.fullmatch(r"[0-9a-f]{40}", asset["revision"])
        assert re.fullmatch(r"[0-9a-f]{64}", asset["sha256"])
        assert int(asset["bytes"]) > 0
        assert asset["destination"].startswith("models/")


def test_asset_manifest_total_matches_expected_download() -> None:
    payload = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert sum(int(asset["bytes"]) for asset in payload["assets"]) == 4508731644

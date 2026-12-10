"""Fetch verified Apache-2.0 protocol commit diffs into gitignored ``data/protocol_history/``.

Queries the ``Opentrons/opentrons`` GitHub REST API for commit patches touching protocol
fixtures and Python API v2 smoke protocols (or harvests a local git repository via
``--local-repo``), mines operational bugfix twins via ``ProtocolHistoryPipeline``, and
records a reproducible SHA-256 ``manifest.json``.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any
import urllib.parse
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from twinstep.history_pipeline import (  # noqa: E402
    ProtocolHistoryPipeline,
    RawProtocolRevision,
    harvest_local_git_repo,
    parse_github_commits_json,
)

OPENTRONS_REPO_URL = "https://github.com/Opentrons/opentrons"
OPENTRONS_COMMITS_API = "https://api.github.com/repos/Opentrons/opentrons/commits"
OPENTRONS_RAW_BASE = "https://raw.githubusercontent.com/Opentrons/opentrons"
OPENTRONS_PROTOCOL_PATHS: tuple[str, ...] = (
    "abr-testing/abr_testing/protocols",
    "shared-data/protocol/fixtures/6/simpleV6.json",
    "shared-data/protocol/fixtures/7/simpleV7.json",
    "shared-data/protocol/fixtures/8/simpleV8.json",
)


def sha256_bytes(data: bytes) -> str:
    """Return lowercase hexadecimal SHA-256 digest of ``data``."""
    return hashlib.sha256(data).hexdigest()


def _github_headers() -> dict[str, str]:
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "twinstep-protocol-history-fetcher/0.1",
    }
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _fetch_json_cached(url: str, cache_file: Path, *, timeout_s: float = 30.0) -> Any:
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    if cache_file.is_file():
        return json.loads(cache_file.read_text(encoding="utf-8"))
    req = urllib.request.Request(url, headers=_github_headers())
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read()
    cache_file.write_bytes(raw)
    return json.loads(raw.decode("utf-8"))


def _fetch_text_optional(url: str, *, timeout_s: float = 20.0) -> str | None:
    req = urllib.request.Request(url, headers={"User-Agent": "twinstep-protocol-history/0.1"})
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw_bytes: bytes = resp.read()
            return raw_bytes.decode("utf-8", errors="replace")
    except OSError:
        return None


def _enrich_protocol_blobs(detail: dict[str, Any], *, timeout_s: float = 20.0) -> None:
    """Attach full parent/child blobs for modified protocol files in a GitHub commit."""
    child_sha = str(detail.get("sha") or "")
    parents = detail.get("parents")
    if not child_sha or not isinstance(parents, list) or not parents:
        return
    first_parent = parents[0]
    if not isinstance(first_parent, dict) or not first_parent.get("sha"):
        return
    parent_sha = str(first_parent["sha"])

    files = detail.get("files")
    if not isinstance(files, list):
        return
    kept_files: list[dict[str, Any]] = []
    for f_entry in files:
        if not isinstance(f_entry, dict):
            continue
        fname = str(f_entry.get("filename") or "")
        is_protocol = fname.startswith(
            ("abr-testing/abr_testing/protocols/", "shared-data/protocol/fixtures/")
        ) and fname.endswith((".py", ".json", ".yaml", ".yml"))
        if not is_protocol:
            continue
        if f_entry.get("status") == "modified" and "before_content" not in f_entry:
            q_file = urllib.parse.quote(fname, safe="/")
            before_txt = _fetch_text_optional(
                f"{OPENTRONS_RAW_BASE}/{parent_sha}/{q_file}", timeout_s=timeout_s
            )
            after_txt = _fetch_text_optional(
                f"{OPENTRONS_RAW_BASE}/{child_sha}/{q_file}", timeout_s=timeout_s
            )
            if before_txt is not None and after_txt is not None:
                f_entry = dict(f_entry)
                f_entry["before_content"] = before_txt
                f_entry["after_content"] = after_txt
        kept_files.append(f_entry)
    detail["files"] = kept_files


def fetch_opentrons_commit_details(
    raw_dir: Path,
    *,
    max_per_path: int = 3,
    timeout_s: float = 30.0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Fetch commit detail JSONs (with file patches) from ``Opentrons/opentrons``."""
    commit_objs: list[dict[str, Any]] = []
    manifest_entries: list[dict[str, Any]] = []
    seen_shas: set[str] = set()

    for rel_path in OPENTRONS_PROTOCOL_PATHS:
        slug = Path(rel_path).stem
        q_path = urllib.parse.quote(rel_path, safe="/")
        list_url = f"{OPENTRONS_COMMITS_API}?path={q_path}&per_page={max_per_path}"
        list_cache = raw_dir / f"commits_list_{slug}.json"
        listing = _fetch_json_cached(list_url, list_cache, timeout_s=timeout_s)
        list_bytes = list_cache.read_bytes()
        manifest_entries.append(
            {
                "file": list_cache.name,
                "url": list_url,
                "spdx_license": "Apache-2.0",
                "bytes": len(list_bytes),
                "sha256": sha256_bytes(list_bytes),
            }
        )
        if not isinstance(listing, list):
            continue
        for entry in listing[:max_per_path]:
            if not isinstance(entry, dict):
                continue
            sha = str(entry.get("sha") or "").strip()
            if not sha or sha in seen_shas:
                continue
            seen_shas.add(sha)
            detail_url = f"{OPENTRONS_COMMITS_API}/{sha}"
            detail_cache = raw_dir / f"commit_{sha[:12]}.json"
            if not detail_cache.is_file():
                detail = _fetch_json_cached(detail_url, detail_cache, timeout_s=timeout_s)
                if isinstance(detail, dict):
                    _enrich_protocol_blobs(detail, timeout_s=timeout_s)
                    detail_cache.write_text(
                        json.dumps(detail, indent=2) + "\n",
                        encoding="utf-8",
                        newline="\n",
                    )
            else:
                detail = json.loads(detail_cache.read_text(encoding="utf-8"))
            d_bytes = detail_cache.read_bytes()
            manifest_entries.append(
                {
                    "file": detail_cache.name,
                    "url": detail_url,
                    "spdx_license": "Apache-2.0",
                    "bytes": len(d_bytes),
                    "sha256": sha256_bytes(d_bytes),
                }
            )
            if isinstance(detail, dict):
                commit_objs.append(detail)

    return commit_objs, manifest_entries


def run_history_fetch(
    data_dir: Path,
    *,
    offline: bool = False,
    local_repo: Path | None = None,
    local_repo_url: str = "https://example.org/local/protocols",
    local_license: str = "MIT",
    max_per_path: int = 3,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    """Fetch/harvest protocol commit diffs, mine twins, and write SHA-256 manifest."""
    raw_dir = data_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    revisions: list[RawProtocolRevision] = []
    manifest_files: list[dict[str, Any]] = []

    if local_repo is not None:
        revisions.extend(
            harvest_local_git_repo(
                local_repo,
                repo_url=local_repo_url,
                spdx_license=local_license,
                for_training=True,
            )
        )

    if not offline:
        gh_commits, dl_entries = fetch_opentrons_commit_details(
            raw_dir, max_per_path=max_per_path, timeout_s=timeout_s
        )
        manifest_files.extend(dl_entries)
        revisions.extend(
            parse_github_commits_json(
                gh_commits,
                repo_url=OPENTRONS_REPO_URL,
                spdx_license="Apache-2.0",
                for_training=True,
            )
        )
    else:
        for cached_commit in sorted(raw_dir.glob("commit_*.json")):
            c_bytes = cached_commit.read_bytes()
            manifest_files.append(
                {
                    "file": cached_commit.name,
                    "url": "offline_cache",
                    "spdx_license": "Apache-2.0",
                    "bytes": len(c_bytes),
                    "sha256": sha256_bytes(c_bytes),
                }
            )
            obj = json.loads(c_bytes.decode("utf-8"))
            if isinstance(obj, dict):
                revisions.extend(
                    parse_github_commits_json(
                        [obj],
                        repo_url=OPENTRONS_REPO_URL,
                        spdx_license="Apache-2.0",
                        for_training=True,
                    )
                )

    pipeline = ProtocolHistoryPipeline(for_training=True)
    twins = pipeline.mine_revisions(revisions)
    out_jsonl = data_dir / "protocol_history_twins.jsonl"
    export_summary = pipeline.export_jsonl(twins, out_jsonl)

    manifest = {
        "schema_version": "twinstep-protocol-history-manifest/v1",
        "downloaded_files": manifest_files,
        "export": export_summary,
    }
    manifest_path = data_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``scripts/fetch_protocol_history.py``."""
    parser = argparse.ArgumentParser(
        description="Fetch Apache-2.0 Opentrons protocol commit diffs or mine a local git repo."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=REPO_ROOT / "data" / "protocol_history",
        help="Gitignored cache and output directory.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Skip live GitHub API calls and mine cached commits / --local-repo.",
    )
    parser.add_argument(
        "--local-repo",
        type=Path,
        default=None,
        help="Optional local git repository path containing protocol revisions.",
    )
    parser.add_argument(
        "--local-license",
        type=str,
        default="MIT",
        help="SPDX license identifier for --local-repo.",
    )
    parser.add_argument(
        "--max-per-path",
        type=int,
        default=3,
        help="Maximum commits to fetch per tracked Opentrons fixture path.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    manifest = run_history_fetch(
        args.data_dir,
        offline=args.offline,
        local_repo=args.local_repo,
        local_license=args.local_license,
        max_per_path=args.max_per_path,
    )
    print(json.dumps(manifest["export"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

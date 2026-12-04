"""Fingerprints of every input the frozen forecast used: data/INPUTS.json (committed, no data values).

python -m pochettino_fit.inputs     # writes data/INPUTS.json

Each entry: path, role, source, date, SHA-256, bytes and row count. Three kinds:
- raw downloads (data/raw/, git-ignored): fingerprints from data/raw/MANIFEST.json, written when downloaded;
- hand-collected FotMob notes (local only): fingerprinted on the header and the first rows that existed at the
  freeze, so rows added later for the tracker do not change it;
- files tracked in git (hand files, config, page data): fingerprinted as they were at the freeze commit
  ("git": true), so later edits that the forecast never read are not mismatches.
Processed files (data/processed/, git-ignored) are fingerprinted as they are now; they predate the freeze.
"""

import datetime as dt
import gzip
import hashlib
import importlib.metadata
import io
import json
import platform
import subprocess
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from pochettino_fit.config import ROOT, load_config

FOTMOB = "data/raw/united_2026_27_fotmob.csv"
FOTMOB_ROWS_AT_FREEZE = 10  # gameweeks 1-10; the notes held exactly these at the freeze (3,031 bytes)
TRACKED = [
    "config.yaml",
    "data/united_squad_2026_27.csv",
    "data/managers_2026_27.csv",
    "data/team_names.csv",
    "data/team_names_manual.csv",
    "data/international_matches.csv",
    "docs/data/profile.json",
    "docs/data/backtest.json",
]
PROCESSED = ["matches.parquet"]
POSTERIOR_SUFFIXES = [".nc", ".states.parquet", ".cs.parquet", ".ls.parquet", ".clubs.parquet"]


def count_rows(path: Path) -> int | None:
    return rows_in(path.name, path.read_bytes())


def rows_in(name: str, data: bytes) -> int | None:
    """Data rows: parquet metadata, or non-blank, non-comment CSV lines minus the header. None otherwise."""
    if name.endswith(".parquet"):
        return pq.ParquetFile(io.BytesIO(data)).metadata.num_rows
    if name.endswith(".csv") or name.endswith(".csv.gz"):
        text = (gzip.decompress(data) if name.endswith(".gz") else data).decode("latin-1")
        lines = [ln for ln in text.splitlines() if ln.strip() and not ln.startswith("#")]
        return max(len(lines) - 1, 0)
    return None


def head_bytes(data: bytes, rows: int) -> bytes:
    """The header line and the next `rows` lines, newlines included."""
    parts = data.split(b"\n")
    return b"\n".join(parts[: rows + 1]) + b"\n"


def fingerprint_bytes(data: bytes, rows: int | None) -> dict[str, Any]:
    return {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data), "rows": rows}


def fingerprint(path: Path, prefix_rows: int | None = None) -> dict[str, Any]:
    if prefix_rows is not None:
        out = fingerprint_bytes(head_bytes(path.read_bytes(), prefix_rows), prefix_rows)
        return {**out, "prefix_rows": prefix_rows}
    return fingerprint_bytes(path.read_bytes(), count_rows(path))


def git_bytes(commit: str, path: str) -> bytes | None:
    r = subprocess.run(["git", "show", f"{commit}:{path}"], cwd=ROOT, capture_output=True)
    return r.stdout if r.returncode == 0 else None


def check(entry: dict[str, Any], root: Path, commit: str | None = None) -> str:
    """'ok', 'mismatch', or 'absent' (file not on this machine, or the freeze commit not in this clone)."""
    if entry.get("git"):
        data = git_bytes(commit, entry["path"]) if commit else None
        if data is None:
            return "absent"
        return "ok" if hashlib.sha256(data).hexdigest() == entry["sha256"] else "mismatch"
    path = root / entry["path"]
    if not path.exists():
        return "absent"
    got = fingerprint(path, entry.get("prefix_rows"))
    return "ok" if got["sha256"] == entry["sha256"] else "mismatch"


def raw_entries(raw: Path) -> list[dict[str, Any]]:
    man = json.loads((raw / "MANIFEST.json").read_text(encoding="utf-8"))
    out = []
    for rel, m in sorted(man.items()):
        p = raw / rel
        out.append(
            {
                "path": f"data/raw/{rel}",
                "role": "raw download",
                "source": m["url"],
                "date": m["downloaded"][:10],
                "sha256": m["sha256"],
                "bytes": m["bytes"],
                "rows": count_rows(p) if p.exists() else None,
            }
        )
    return out


def mtime_date(p: Path) -> str:
    return dt.datetime.fromtimestamp(p.stat().st_mtime, dt.UTC).strftime("%Y-%m-%d")


def processed_entries(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    proc = ROOT / cfg["paths"]["processed"]
    post = Path(cfg["forecast"]["posterior"])
    names = PROCESSED + [post.with_suffix(s).name for s in POSTERIOR_SUFFIXES]
    return [
        {
            "path": f"data/processed/{n}",
            "role": "processed (built locally)",
            "source": "built by this package from the raw files above",
            "date": mtime_date(proc / n),
            **fingerprint(proc / n),
        }
        for n in names
    ]


def tracked_entries(commit: str) -> list[dict[str, Any]]:
    out = []
    for rel in TRACKED:
        data = git_bytes(commit, rel)
        if data is None:
            raise FileNotFoundError(f"{rel} not in commit {commit}")
        out.append(
            {
                "path": rel,
                "role": "tracked in git",
                "git": True,
                "source": f"this repository at {commit[:7]}",
                "date": last_change(commit, rel),
                **fingerprint_bytes(data, rows_in(rel, data)),
            }
        )
    return out


def last_change(commit: str, rel: str) -> str:
    r = subprocess.run(
        ["git", "log", "-1", "--format=%cs", commit, "--", rel],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return r.stdout.strip()


def fotmob_entry() -> dict[str, Any]:
    p = ROOT / FOTMOB
    return {
        "path": FOTMOB,
        "role": "hand-collected notes (local only, never published)",
        "source": "FotMob match pages, copied by hand; fingerprint covers the header and gameweeks 1-10",
        "date": "2026-11-13",
        **fingerprint(p, FOTMOB_ROWS_AT_FREEZE),
    }


KEY_PACKAGES = [
    "numpy",
    "pandas",
    "scipy",
    "statsmodels",
    "pymc",
    "pytensor",
    "arviz",
    "xarray",
    "numba",
    "pyarrow",
    "h5netcdf",
]


def environment(freeze_time: str) -> dict[str, Any]:
    """Python and key package versions here, and which packages changed after the freeze."""
    dists = list(importlib.metadata.distributions())
    cutoff = dt.datetime.fromisoformat(freeze_time).timestamp()
    later = sorted({d.metadata["Name"] for d in dists if d._path.stat().st_mtime > cutoff})  # type: ignore[attr-defined]
    return {
        "python": platform.python_version(),
        "platform": platform.system(),
        "packages": {k: importlib.metadata.version(k) for k in KEY_PACKAGES},
        "freeze_commit_time": freeze_time,
        "packages_changed_after_freeze": later,
        "lock_file": "requirements.lock",
    }


def commit_time(commit: str) -> str:
    r = subprocess.run(
        ["git", "show", "-s", "--format=%cI", commit], cwd=ROOT, capture_output=True, text=True, check=True
    )
    return r.stdout.strip()


def build(cfg: dict[str, Any]) -> dict[str, Any]:
    fdir = ROOT / cfg["paths"]["forecasts"]
    frozen = json.loads(sorted(fdir.glob("*.json"))[0].read_text(encoding="utf-8"))
    commit = frozen["git"]["commit"]
    files = raw_entries(ROOT / cfg["paths"]["raw"]) + [fotmob_entry()] + processed_entries(cfg)
    return {
        "frozen_forecast": f"docs/forecasts/{frozen['frozen_on']}.json",
        "commit": commit,
        "note": "Fingerprints only (path, SHA-256, size, row count, source, date); no data values. "
        "Check with pytest tests/test_inputs.py: files not on this machine are skipped.",
        "environment": environment(commit_time(commit)),
        "files": files + tracked_entries(commit),
    }


def main() -> None:
    cfg = load_config()
    out = build(cfg)
    path = ROOT / "data" / "INPUTS.json"
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(out['files'])} input files fingerprinted -> {path}")


if __name__ == "__main__":
    main()

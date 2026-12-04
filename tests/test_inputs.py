"""Input fingerprints of the frozen forecast (data/INPUTS.json): helpers, and local files against it."""

import gzip
import json
from pathlib import Path

import pandas as pd
import pytest

from pochettino_fit import inputs as I
from pochettino_fit.config import ROOT


def test_rows_counts_csv_without_comments_or_blank_lines(tmp_path: Path) -> None:
    p = tmp_path / "a.csv"
    p.write_text("# note\na,b\n1,2\n3,4\n\n", encoding="utf-8")
    assert I.count_rows(p) == 2


def test_rows_for_gzip_parquet_and_other(tmp_path: Path) -> None:
    g = tmp_path / "a.csv.gz"
    with gzip.open(g, "wt", encoding="utf-8") as f:
        f.write("a\n1\n2\n3\n")
    assert I.count_rows(g) == 3
    q = tmp_path / "a.parquet"
    pd.DataFrame({"x": range(5)}).to_parquet(q)
    assert I.count_rows(q) == 5
    j = tmp_path / "a.json"
    j.write_text("{}", encoding="utf-8")
    assert I.count_rows(j) is None


def test_prefix_fingerprint_ignores_rows_added_later(tmp_path: Path) -> None:
    p = tmp_path / "notes.csv"
    p.write_bytes(b"h\n1\n2\n")
    before = I.fingerprint(p, prefix_rows=2)
    p.write_bytes(b"h\n1\n2\n3\n")
    assert I.fingerprint(p, prefix_rows=2) == before
    assert before["rows"] == 2 and before["bytes"] == 6


def test_check_reports_ok_absent_and_mismatch(tmp_path: Path) -> None:
    p = tmp_path / "x.csv"
    p.write_text("a\n1\n", encoding="utf-8")
    entry = {"path": "x.csv", **I.fingerprint(p)}
    assert I.check(entry, tmp_path) == "ok"
    p.write_text("a\n2\n", encoding="utf-8")
    assert I.check(entry, tmp_path) == "mismatch"
    assert I.check({**entry, "path": "missing.csv"}, tmp_path) == "absent"


def test_local_files_match_inputs_json() -> None:
    """Every input present on this machine matches its fingerprint; absent ones (CI: raw data) are skipped."""
    rec = json.loads((ROOT / "data" / "INPUTS.json").read_text(encoding="utf-8"))
    status = {e["path"]: I.check(e, ROOT, rec["commit"]) for e in rec["files"]}
    assert not [p for p, s in status.items() if s == "mismatch"]
    if all(s != "ok" for s in status.values()):
        pytest.skip("no input files available locally")

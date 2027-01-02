"""Three-way forecast scores, Shin's margin removal and the data-driven choice of margin method."""

import numpy as np
import pandas as pd
import pytest

from pochettino_fit import market as M
from pochettino_fit import scoring as SC


# ---------- scores, against hand-computed values ----------
def test_rps_hand_examples() -> None:
    # cumulative forecast [0.5, 0.8], outcome draw -> cumulative [0, 1]: ((0.5)^2 + (0.2)^2) / 2 = 0.145
    p = np.array([[0.5, 0.3, 0.2]])
    assert SC.rps(p, np.array([1])).tolist() == pytest.approx([0.145])
    # home win: ((0.5)^2 + (0.2)^2) / 2 = 0.145 ; away win: ((0.5)^2 + (0.8)^2) / 2 = 0.445
    assert SC.rps(p, np.array([0])).tolist() == pytest.approx([0.145])
    assert SC.rps(p, np.array([2])).tolist() == pytest.approx([0.445])
    # a sure, correct forecast scores 0; a sure home win when the away side won scores 1 (the worst)
    sure = np.array([[1.0, 0.0, 0.0]])
    assert SC.rps(sure, np.array([0])).tolist() == pytest.approx([0.0])
    assert SC.rps(sure, np.array([2])).tolist() == pytest.approx([1.0])


def test_rps_respects_the_order_of_outcomes() -> None:
    """A home-win forecast is punished less for a draw than for an away win (Brier and log cannot see it)."""
    p = np.array([[0.7, 0.2, 0.1]] * 2)
    draw, away = SC.rps(p, np.array([1, 2]))
    assert draw < away
    # the same mass on the wrong outcome, placed next to or far from the truth
    near, far = np.array([[0.2, 0.6, 0.2]]), np.array([[0.2, 0.2, 0.6]])
    assert SC.rps(near, np.array([0]))[0] < SC.rps(far, np.array([0]))[0]
    assert SC.brier(near, np.array([0]))[0] == pytest.approx(SC.brier(far, np.array([0]))[0])
    assert SC.log_loss(near, np.array([0]))[0] == pytest.approx(SC.log_loss(far, np.array([0]))[0])


def test_brier_and_log_hand_examples_and_market_aliases() -> None:
    p = np.array([[0.5, 0.3, 0.2]])
    assert SC.brier(p, np.array([1])).tolist() == pytest.approx([0.25 + 0.49 + 0.04])
    assert SC.log_loss(p, np.array([2])).tolist() == pytest.approx([-np.log(0.2)])
    # market keeps the same functions, so existing outputs do not change
    assert M.brier is SC.brier and M.log_loss is SC.log_loss


def test_all_scores_returns_means() -> None:
    p = np.array([[0.5, 0.3, 0.2], [0.2, 0.3, 0.5]])
    y = np.array([0, 2])
    s = SC.all_scores(p, y)
    assert s["matches"] == 2
    assert s["brier"] == pytest.approx(float(SC.brier(p, y).mean()))
    assert s["log_loss"] == pytest.approx(float(SC.log_loss(p, y).mean()))
    assert s["rps"] == pytest.approx(float(SC.rps(p, y).mean()))


# ---------- Shin ----------
def test_shin_removes_the_margin_and_leaves_fair_odds_alone() -> None:
    odds = np.array([[2.0, 3.4, 4.0], [1.3, 5.5, 11.0], [1.05, 15.0, 41.0]])
    p = M.shin(odds)
    assert np.allclose(p.sum(1), 1.0)
    assert np.all(p > 0)
    assert np.allclose(M.shin(np.array([[2.0, 4.0, 4.0]])), [[0.5, 0.25, 0.25]])


def test_shin_scales_a_row_without_margin_proportionally() -> None:
    odds = np.array([[8.7, 5.79, 1.56]])  # 1/odds sum to 0.93: a data error seen in average odds
    assert M.shin(odds) == pytest.approx(M.proportional(odds))


def test_rows_without_margin_are_dropped_and_counted() -> None:
    d = pd.DataFrame({"o1": [2.0, 8.7], "o2": [3.4, 5.79], "o3": [4.0, 1.56], "hg": [1, 0], "ag": [0, 3]})
    kept, dropped = SC.with_margin(d)
    assert dropped == 1 and kept.o1.tolist() == [2.0]


def test_shin_shades_the_longshot_more_than_proportional() -> None:
    odds = np.array([[1.3, 5.5, 11.0]])
    assert M.shin(odds)[0, 2] < M.proportional(odds)[0, 2]
    assert M.shin(odds)[0, 0] > M.proportional(odds)[0, 0]


def test_shin_recovers_the_true_chances_from_shin_style_odds() -> None:
    """Build odds with Shin's own model (insider share z) and check the method undoes them."""
    true, z = np.array([0.6, 0.25, 0.15]), 0.03
    # Shin's implied price: pi_i = sqrt(z p_i + (1 - z) p_i^2) * sum_j sqrt(z p_j + (1 - z) p_j^2)
    root = np.sqrt(z * true + (1 - z) * true**2)
    odds = 1.0 / (root * root.sum())
    assert (1 / odds).sum() > 1.0
    assert M.shin(odds[None])[0] == pytest.approx(true, abs=1e-8)


def test_devig_knows_all_three_methods() -> None:
    odds = np.array([[2.0, 3.4, 4.0]])
    for m in M.MARGIN_METHODS:
        assert np.allclose(M.devig(odds, m).sum(1), 1.0)
    with pytest.raises(KeyError):
        M.devig(odds, "made-up")


# ---------- choosing the margin method ----------
def synthetic_season(method_odds: str, n: int, seed: int) -> pd.DataFrame:
    """Matches whose results follow known chances, priced with Shin-style longshot shading."""
    rng = np.random.default_rng(seed)
    home = rng.uniform(0.2, 0.75, n)
    draw = (1 - home) * rng.uniform(0.3, 0.55, n)
    true = np.stack([home, draw, 1 - home - draw], 1)
    y = np.array([rng.choice(3, p=t) for t in true])
    z = 0.04
    root = np.sqrt(z * true + (1 - z) * true**2)
    odds = 1.0 / (root * root.sum(1, keepdims=True))
    hg, ag = np.where(y == 0, 1, 0), np.where(y == 2, 1, 0)
    return pd.DataFrame(
        {"hg": hg, "ag": ag, "o1": odds[:, 0], "o2": odds[:, 1], "o3": odds[:, 2], "league": method_odds}
    )


def test_margin_comparison_picks_the_method_with_the_best_log_score() -> None:
    d = synthetic_season("X", 20000, 7)
    out = SC.compare_margin_methods(d)
    assert set(out["methods"]) == set(M.MARGIN_METHODS)
    assert out["matches"] == 20000
    best = min(out["methods"], key=lambda m: out["methods"][m]["log_loss"])
    assert out["chosen"] == best
    # the odds shade longshots, so the method that ignores this (proportional) scores worst
    assert out["methods"]["proportional"]["log_loss"] > out["methods"]["shin"]["log_loss"]
    for m in M.MARGIN_METHODS:
        assert set(out["methods"][m]) == {"brier", "log_loss", "rps", "matches"}


def test_margin_comparison_reports_each_group() -> None:
    d = pd.concat([synthetic_season("A", 300, 1), synthetic_season("B", 200, 2)], ignore_index=True)
    out = SC.compare_margin_methods(d, by="league")
    assert out["by_league"]["A"]["proportional"]["matches"] == 300
    assert out["by_league"]["B"]["shin"]["matches"] == 200


def test_paired_intervals_measure_the_gap_to_the_chosen_method() -> None:
    d = synthetic_season("X", 2000, 3)
    out = SC.paired_intervals(d, "shin", 200, 1, 0.9)
    assert set(out) == {"proportional", "power"}
    for v in out.values():
        lo, hi = v["interval"]
        assert lo <= v["log_loss_difference"] <= hi


# ---------- what scoring.json holds ----------
def local_market_rows() -> list[dict]:
    return [
        {
            "date": "2026-11-22",
            "opponent": "Liverpool",
            "venue": "away",
            "goals_for": 1,
            "goals_against": 1,
            "points": 1,
            "model_p": [0.3, 0.3, 0.4],
            "market_p": [0.2, 0.25, 0.55],
        },
        {
            "date": "2026-11-28",
            "opponent": "Brentford",
            "venue": "home",
            "goals_for": 2,
            "goals_against": 0,
            "points": 3,
            "model_p": [0.55, 0.25, 0.2],
            "market_p": [0.6, 0.22, 0.18],
        },
    ]


def test_frozen_vs_market_contest_is_labelled_and_scored() -> None:
    out = SC.frozen_vs_market(local_market_rows())
    assert out["label"] == "frozen model vs market with later information"
    assert out["matches"] == 2
    y = np.array([1, 0])
    model = np.array([[0.3, 0.3, 0.4], [0.55, 0.25, 0.2]])
    assert out["model"]["rps"] == pytest.approx(float(SC.rps(model, y).mean()))
    assert set(out["model"]) == set(out["market"]) == {"brier", "log_loss", "rps", "matches"}
    assert set(out["difference"]) == {"brier", "log_loss", "rps"}
    assert out["difference"]["rps"] == pytest.approx(out["model"]["rps"] - out["market"]["rps"])
    for k in ("brier", "log_loss", "rps"):
        lo, hi = out["difference_interval"][k]
        assert lo <= out["difference"][k] <= hi


def test_no_tracked_matches_yet() -> None:
    out = SC.frozen_vs_market([])
    assert out["matches"] == 0 and out["model"] is None and out["difference_interval"] is None


def test_published_scores_hold_no_market_probabilities() -> None:
    pub = SC.build(local_market_rows(), {"chosen": "shin"})

    def walk(x):
        if isinstance(x, dict):
            for k, v in x.items():
                assert "market_p" not in k
                yield from walk(v)
        elif isinstance(x, list):
            yield x
            for v in x:
                yield from walk(v)

    lists = list(walk(pub))
    for r in local_market_rows():
        assert not any(
            len(v) == 3 and v == pytest.approx(r["market_p"])
            for v in lists
            if all(isinstance(a, float) for a in v)
        )
    assert "per_match" not in pub["frozen_vs_market"]
    assert pub["fair_contest"]["status"] == "pending"
    assert pub["fair_contest"]["label"] == "live model refitted weekly vs closing odds"
    # per-match scores are published for the model only (they are ours)
    assert [m["date"] for m in pub["model_per_match"]] == ["2026-11-22", "2026-11-28"]
    assert set(pub["model_per_match"][0]) == {
        "date",
        "opponent",
        "venue",
        "result",
        "brier",
        "log_loss",
        "rps",
    }


def test_config_margin_method_matches_the_published_choice() -> None:
    import json

    from pochettino_fit.config import ROOT, load_config

    cfg = load_config()
    choice = json.loads((ROOT / cfg["paths"]["docs_data"] / "margin_choice.json").read_text(encoding="utf-8"))
    assert cfg["market"]["margin_method"] == choice["chosen"]
    assert all(s < cfg["forecast"]["season"] for s in choice["seasons"] + choice["check"]["seasons"])


# ---------- market averages are published in blocks, so no single match can be worked out ----------
def many_rows(n: int) -> list[dict]:
    rng, rows = np.random.default_rng(5), []
    for i in range(n):
        p = rng.dirichlet([4, 3, 4])
        gf, ga = [(2, 0), (1, 1), (0, 1)][rng.integers(3)]
        rows.append(
            {
                "date": str((pd.Timestamp("2026-11-22") + pd.Timedelta(days=7 * i)).date()),
                "opponent": f"Club {i}",
                "venue": "home",
                "goals_for": gf,
                "goals_against": ga,
                "points": 3 if gf > ga else 1 if gf == ga else 0,
                "model_p": [0.4, 0.3, 0.3],
                "market_p": p.tolist(),
            }
        )
    return rows


def test_market_scores_cover_whole_blocks_only() -> None:
    got = [SC.published_matches(n, first=8, block=5) for n in (0, 7, 8, 12, 13, 27, 28)]
    assert got == [0, 0, 8, 8, 13, 23, 28]
    with pytest.raises(ValueError):
        SC.published_matches(8, first=8, block=1)  # a block of one match is that match's probability


def test_successive_files_never_reveal_a_single_match() -> None:
    """Differencing the published market averages of any two days spans no match or at least a whole block."""
    rows, blocks = many_rows(28), {"first": 8, "block": 5}
    seen = {}
    for n in range(29):
        c = SC.build(rows[:n], {"chosen": "shin"}, blocks=blocks)["frozen_vs_market"]
        key = c["matches"]
        if key in seen:
            assert c == seen[key]  # nothing about the market moves inside a block
        seen[key] = c
    counts = sorted(seen)
    assert counts == [0, 8, 13, 18, 23, 28]
    assert min(np.diff(counts)) >= 5


def test_a_block_covers_the_model_and_the_market_alike() -> None:
    out = SC.build(many_rows(10), {"chosen": "shin"}, blocks={"first": 8, "block": 5})
    c = out["frozen_vs_market"]
    assert c["model"]["matches"] == c["market"]["matches"] == c["matches"] == 8
    assert len(out["model_per_match"]) == 10  # our own scores stay up to date
    assert c["market"]["log_loss"] == round(c["market"]["log_loss"], 3)


def test_published_files_hold_no_match_by_match_market_scores() -> None:
    import json

    from pochettino_fit.config import ROOT, load_config

    cfg = load_config()
    data = ROOT / cfg["paths"]["docs_data"]
    market = json.loads((data / "market.json").read_text(encoding="utf-8"))
    scores = json.loads((data / "scoring.json").read_text(encoding="utf-8"))
    assert "running" not in market
    assert all("market_log_loss" not in m and "market_brier" not in m for m in market["matches"])
    n = scores["frozen_vs_market"]["matches"]
    assert n == SC.published_matches(len(market["matches"]), **cfg["scoring"]["market_blocks"])


def test_small_sample_interval_covers_at_its_stated_level() -> None:
    rng = np.random.default_rng(8)
    x = rng.normal(0.03, 0.2, (4000, 8))
    hit = [lo <= 0.03 <= hi for lo, hi in (SC.t_interval(r, 0.9) for r in x)]
    assert np.mean(hit) == pytest.approx(0.9, abs=0.015)
    assert SC.t_interval(x[0][:1], 0.9) is None

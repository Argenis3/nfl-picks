"""Calificacion de picks y registro previo al partido (sin red)."""
import numpy as np
import pandas as pd
import pytest

from nflapp import history as H

K = pd.Timestamp("2026-10-04 17:00")


def _priced(**kw):
    r = {"game_id": "g1", "season": 2026, "week": 4, "kickoff_utc": K, "home_team": "BUF", "away_team": "MIA",
         "p_home_win": 0.7, "home_moneyline": -200, "away_moneyline": 170,
         "spread_line": 3.0, "p_home_cover": 0.40, "p_away_cover": 0.52, "home_spread_odds": -110, "away_spread_odds": -110,
         "total_line": 44.0, "p_over": 0.38, "p_under": 0.60, "over_odds": -110, "under_odds": -110}
    return pd.DataFrame([{**r, **kw}])


def _final(home, away):
    return pd.DataFrame([{"game_id": "g1", "home_score": home, "away_score": away, "played": True}])


def _grade(home, away, **kw):
    d = H.grade_games(H.game_rows(_priced(**kw)), _final(home, away))
    return d.set_index("market").gano


def test_grades_each_market_from_the_picked_side():
    r = _grade(24, 23)  # local por 1, 47 puntos
    assert r["ganador"] == 1   # BUF gana
    assert r["spread"] == 1    # MIA +3 pierde por 1
    assert r["total"] == 0     # Under 44
    r = _grade(10, 20)
    assert (r["ganador"], r["spread"], r["total"]) == (0, 1, 1)


def test_push_is_neither_hit_nor_miss():
    r = _grade(23, 20)  # local por 3 exactos
    assert np.isnan(r["spread"])
    assert np.isnan(_grade(24, 20)["total"])


def test_home_favorite_and_underdog_lines_have_the_right_sign():
    home = H.game_rows(_priced(p_home_cover=0.55, p_away_cover=0.40)).set_index("market")
    assert home.loc["spread", ["side", "line"]].tolist() == ["BUF", -3.0]
    assert _grade(24, 23, p_home_cover=0.55, p_away_cover=0.40)["spread"] == 0
    away = H.game_rows(_priced()).set_index("market")
    assert away.loc["spread", ["side", "line"]].tolist() == ["MIA", 3.0]


def test_summary_counts_pushes_as_returned_money():
    d = H.grade_games(H.game_rows(_priced()), _final(23, 20))
    s = H.summary(d)
    assert (s["Alta"]["ok"], s["Alta"]["n"]) == (1, 1)
    assert s["Alta"]["retorno"] == pytest.approx(50)
    assert s["Baja"]["n"] == 0 and s["Baja"]["retorno"] == 0


def test_log_never_rewrites_a_started_game():
    old = pd.DataFrame({"game_id": ["g1", "g2"], "market": "total", "kickoff_utc": [K, K + pd.Timedelta(days=1)], "p": [0.6, 0.6]})
    new = old.assign(p=0.9)
    out = H.merge_log(old, new, K + pd.Timedelta(hours=1), ["game_id", "market"]).set_index("game_id").p
    assert out["g1"] == 0.6 and out["g2"] == 0.9


def test_no_td_picks_are_left_out():
    rows = pd.DataFrame({"game_id": "g1", "season": 2026, "week": 4, "player_id": ["a", "b"], "player_display_name": ["A", "B"],
                         "market": "anytime_td", "line": 0.5, "p_over": [0.7, 0.2], "origen": "reconstruido"})
    actual = pd.DataFrame({"game_id": "g1", "player_id": ["a", "b"], "market": "anytime_td", "actual": [1, 0]})
    d = H.grade_props(rows, actual, _priced())
    assert d.player_id.tolist() == ["a"] and d.gano.tolist() == [1.0]

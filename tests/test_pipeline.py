"""Prueba de integracion con datos reales procesados y clima simulado (sin red)."""
from pathlib import Path

import pandas as pd
import pytest

from nflapp.config import PROCESSED, RESULTS
from nflapp.data.stadiums import stadium_table
from nflapp import predict as P

pytestmark = pytest.mark.skipif(not (RESULTS / "backtest" / "game_predictions.parquet").exists(),
                                reason="requiere datos procesados y backtest")


def test_bad_weather_lowers_total_and_passing():
    g, tg, pg = P.load()
    bt = pd.read_parquet(RESULTS / "backtest" / "game_predictions.parquet")
    t = P.upcoming(g)
    t = t[~t.played].head(4)
    calm = pd.DataFrame({"game_id": t.game_id, "indoor": 0, "temp_f": 55.0, "wind_mph": 5.0, "precip_in": 0.0,
                         "rain_level": 0.0, "snow": 0.0, "wet": 0.0, "source": "open-meteo"})
    storm = calm.assign(wind_mph=22.0, precip_in=0.15, rain_level=2.0, wet=0.9)
    a, _, _ = P.game_picks(g, tg, t, calm, bt)
    b, _, _ = P.game_picks(g, tg, t, storm, bt)
    # Un techo retractil sin confirmar se cierra solo con lluvia: tampoco debe moverse.
    retract = t.stadium_id.map(stadium_table().set_index("stadium_id").default_roof).eq("retractable")
    outdoor = ~(t.roof.isin(["dome", "closed"]) | retract).to_numpy()
    assert (b.fair_total.to_numpy()[outdoor] < a.fair_total.to_numpy()[outdoor] - 2).all()
    pa, _ = P.props_projections(pg, g, t, calm, None)
    pb, _ = P.props_projections(pg, g, t, storm, None)
    m = pa.merge(pb, on=["game_id", "player_id", "market"], suffixes=("_calm", "_storm"))
    # Solo partidos al aire libre: en un domo el clima no debe mover nada.
    py = m[(m.market == "passing_yards") & m.game_id.isin(t.game_id[outdoor])]
    assert (py.proj_storm < py.proj_calm).mean() > 0.9


def test_one_announced_qb_per_team():
    g, _, pg = P.load()
    t = P.upcoming(g)
    t = t[~t.played].head(6)
    proj, _ = P.props_projections(pg, g, t, None, None)
    qb = proj[proj.market == "passing_yards"]
    assert not qb.duplicated("team").any()
    for team, pid in P.expected_qbs(t).items():
        if isinstance(pid, str):
            assert qb[qb.team == team].player_id.tolist() == [pid]

"""Linea de comandos.

  python -m nflapp.cli update [--full]   descarga + construye + backtest
  python -m nflapp.cli backtest          solo backtests (partido, clima-totales, props)
  python -m nflapp.cli week [--no-weather] picks de la proxima jornada en consola
"""
import argparse
import json

import numpy as np
import pandas as pd

from .config import PROCESSED, RESULTS


def run_backtests(log=print, props=True):
    from .backtest import walk_forward, evaluate, edge_table
    from .models.game_model import GameConfig
    from .models.market_model import walk_forward_adjust

    g = pd.read_parquet(PROCESSED / "games.parquet")
    tg = pd.read_parquet(PROCESSED / "team_games.parquet")
    out = RESULTS / "backtest"
    out.mkdir(parents=True, exist_ok=True)
    log("backtest de partidos 2014-hoy...")
    pred = walk_forward(g, tg, 2014, int(g.season.max()), GameConfig())
    pred.to_parquet(out / "game_predictions.parquet", index=False)
    rep = {"config": vars(GameConfig()), **evaluate(pred[pred.season >= 2018])}
    q = walk_forward_adjust(pred, 2018, "total")
    d = (q.fair_total - q.total_line).to_numpy()
    o = np.sign(q.game_total - q.total_line).to_numpy()
    tab = edge_table(d, o, (0.5, 1, 1.5, 2, 3))
    tab.to_csv(out / "weather_totals.csv", index=False)
    rep["totales_clima_walk_forward"] = tab.to_dict("records")
    (out / "game_report.json").write_text(json.dumps(rep, indent=2, default=float))
    log("partidos ok")
    if props:
        from . import props_backtest
        log("backtest de props (~30 s)...")
        r = props_backtest.run()
        r.to_parquet(out / "props_predictions.parquet", index=False)
        props_backtest.score(r).to_csv(out / "props_scores.csv", index=False)
        log("props ok")
    else:
        from . import props_backtest
        log("props de la temporada actual (~10 s)...")
        props_backtest.refresh_season(int(g.season.max())).to_parquet(out / "props_predictions.parquet", index=False)
    from . import history
    log("historial de picks...")
    history.build_reconstructed(g, pred)


def update(full=False, log=print):
    from .data.sources import download_all
    from .data.build import build
    download_all(only_current=not full, log=log)
    build(log=log)
    # el backtest completo de props solo hace falta en la actualizacion completa;
    # en la semanal se rehace nada mas la temporada actual
    run_backtests(log=log, props=full)
    from . import history
    try:
        history.save_upcoming(log=log)
    except Exception as e:  # guardar picks no debe impedir que se publiquen los datos
        log(f"AVISO: no se guardaron los picks de la semana: {type(e).__name__}: {e}")


def week(use_weather=True):
    from . import predict as P
    from .data.stadiums import stadium_table
    from .data.weather import forecast_for_games
    g, tg, pg = P.load()
    bt = pd.read_parquet(RESULTS / "backtest" / "game_predictions.parquet")
    t = P.upcoming(g)
    t = t[~t.played]
    wx = forecast_for_games(t, stadium_table()) if use_weather else None
    picks, gm, meta = P.game_picks(g, tg, t, wx, bt)
    cols = ["game_id", "spread_line", "model_margin", "p_home_cover", "total_line", "fair_total",
            "weather_adj_total", "p_over", "ev_over", "ev_under", "p_home_win", "market_p_home", "wind_mph", "wet"]
    print(picks[[c for c in cols if c in picks]].round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["update", "backtest", "week"])
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--no-weather", action="store_true")
    a = ap.parse_args()
    if a.cmd == "update":
        update(full=a.full)
    elif a.cmd == "backtest":
        run_backtests()
    else:
        week(not a.no_weather)


if __name__ == "__main__":
    main()

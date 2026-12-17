"""Backtest walk-forward del modelo de partido y evaluacion contra el mercado.

Regla de oro: para cada semana se entrena SOLO con partidos jugados antes del
primer kickoff de esa semana. Nada del futuro se filtra.

Limitacion honesta: en el backtest usamos el clima OBSERVADO. Al apostar solo
tendras el pronostico, que es mas incierto, asi que el efecto real del clima en
tus apuestas sera algo menor que el medido aqui (sobre todo con lluvia, que se
pronostica peor que el viento o la temperatura).
"""
import json
from dataclasses import asdict

import numpy as np
import pandas as pd

from .config import PROCESSED, RESULTS
from .models.game_model import GameModel, GameConfig
from .models.weather_effects import fit_weather_effects


def walk_forward(games, team_games, start, end, config: GameConfig, log=None) -> pd.DataFrame:
    out, wx_cache = [], {}
    played = games[games.played & games.season.between(start, end)]
    for (season, week), grp in played.groupby(["season", "week"], sort=True):
        cutoff = grp.kickoff_utc.min().normalize()
        if config.use_weather and season not in wx_cache:
            # efectos de clima: se re-estiman una vez por temporada (cambian muy poco)
            first = games[games.season == season].kickoff_utc.min().normalize()
            wx_cache[season] = fit_weather_effects(team_games, first)
        m = GameModel(config).fit(team_games, cutoff, weather=wx_cache.get(season))
        out.append(m.predict(grp))
        if log and week == 1:
            log(f"{season}...")
    return pd.concat(out, ignore_index=True)


def blend_weight(model, market, actual) -> float:
    """lambda que minimiza E[(actual - (l*model + (1-l)*market))^2].
    Solucion cerrada: regresion de (actual-market) sobre (model-market) sin intercepto."""
    d = np.asarray(model) - np.asarray(market)
    return float(np.clip(np.dot(d, np.asarray(actual) - market) / np.dot(d, d), 0, 1))


def edge_table(diff, outcome, thresholds=(0.5, 1, 1.5, 2, 3, 4)) -> pd.DataFrame:
    """Tasa de acierto cuando apuestas al lado que favorece el modelo, solo si
    |modelo - linea| >= umbral. outcome: +1 gano el lado 'over/local', -1 perdio, 0 push."""
    rows = []
    for t in thresholds:
        sel = np.abs(diff) >= t
        res = np.sign(diff[sel]) * outcome[sel]
        n = int((res != 0).sum())
        wins = int((res > 0).sum())
        rows.append({"umbral": t, "apuestas": n, "ganadas": wins,
                     "hit_rate": wins / n if n else np.nan,
                     # ROI a -110: gana 0.909, pierde 1
                     "roi_-110": (wins * 0.9091 - (n - wins)) / n if n else np.nan})
    return pd.DataFrame(rows)


def evaluate(pred: pd.DataFrame) -> dict:
    p = pred.dropna(subset=["spread_line", "total_line"]).copy()
    r = {"partidos": len(p)}
    r["mae_margen_modelo"] = float((p.model_margin - p.home_margin).abs().mean())
    r["mae_margen_mercado"] = float((p.spread_line - p.home_margin).abs().mean())
    r["mae_total_modelo"] = float((p.model_total - p.game_total).abs().mean())
    r["mae_total_mercado"] = float((p.total_line - p.game_total).abs().mean())
    r["lambda_spread"] = blend_weight(p.model_margin, p.spread_line, p.home_margin)
    r["lambda_total"] = blend_weight(p.model_total, p.total_line, p.game_total)
    r["sigma_margen"] = float((p.home_margin - (r["lambda_spread"] * p.model_margin + (1 - r["lambda_spread"]) * p.spread_line)).std())
    r["sigma_total"] = float((p.game_total - (r["lambda_total"] * p.model_total + (1 - r["lambda_total"]) * p.total_line)).std())
    return r


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=2014)
    ap.add_argument("--end", type=int, default=2026)
    ap.add_argument("--config", help="JSON con GameConfig")
    a = ap.parse_args()
    g = pd.read_parquet(PROCESSED / "games.parquet")
    tg = pd.read_parquet(PROCESSED / "team_games.parquet")
    cfg = GameConfig(**json.load(open(a.config))) if a.config else GameConfig()
    pred = walk_forward(g, tg, a.start, a.end, cfg, log=print)
    out = RESULTS / "backtest"
    out.mkdir(parents=True, exist_ok=True)
    pred.to_parquet(out / "game_predictions.parquet", index=False)
    rep = {"config": asdict(cfg), **evaluate(pred)}
    p = pred.dropna(subset=["spread_line", "total_line"])
    ats = np.sign(p.home_margin - p.spread_line).to_numpy()
    ou = np.sign(p.game_total - p.total_line).to_numpy()
    rep["spread_edges"] = edge_table((p.model_margin - p.spread_line).to_numpy(), ats).to_dict("records")
    rep["total_edges"] = edge_table((p.model_total - p.total_line).to_numpy(), ou).to_dict("records")
    (out / "game_report.json").write_text(json.dumps(rep, indent=2, default=float))
    print(json.dumps(rep, indent=2, default=float))


if __name__ == "__main__":
    main()

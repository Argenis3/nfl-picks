"""Backtest de props: modelo nuevo vs tu metodo V3 (frecuencia historica).

No hay lineas historicas de props gratis, asi que usamos una linea PROXY:
la mediana de los ultimos 8 partidos del jugador, llevada a x.5. Las casas
ponen sus lineas cerca de la mediana esperada, asi que es un banco de prueba
razonable para medir CALIBRACION (si decimos 60%, pasa ~60%?) y para comparar
metodos entre si. No mide rentabilidad contra lineas reales.

Metricas: Brier (menor = mejor) y log-loss sobre P(over).
"""
import json

import numpy as np
import pandas as pd

from .config import PROCESSED, RESULTS
from .models.props_model import add_features, fit_all, eligible, MARKETS


def proxy_line(f: pd.DataFrame, col: str) -> pd.Series:
    med = f.groupby("player_id")[col].transform(lambda s: s.rolling(8, min_periods=4).median().shift(1))
    return np.floor(med) + 0.5


def v3_prob(f: pd.DataFrame, col: str, line: pd.Series) -> np.ndarray:
    """Metodo V3: (aciertos + .5) / (n + 1) en los ultimos 12 registros."""
    out = np.full(len(f), np.nan)
    for pid, idx in f.groupby("player_id").indices.items():
        v = f[col].to_numpy(float)[idx]
        L = line.to_numpy()[idx]
        for j in range(len(idx)):
            h = v[max(0, j - 12):j]
            if len(h) >= 8 and np.isfinite(L[j]):
                out[idx[j]] = ((h > L[j]).sum() + 0.5) / (len(h) + 1)
    return out


def run(seasons=(2022, 2023, 2024, 2025, 2026)):
    pg = pd.read_parquet(PROCESSED / "player_games.parquet")
    f = add_features(pg)
    rows = []
    for s in seasons:
        start = f[f.season == s].kickoff_utc.min()
        models = fit_all(f, start)
        test = f[(f.season == s)].copy()
        for mk, m in models.items():
            col = MARKETS[mk][0]
            t = test[eligible(test, mk) & test[col].notna()].copy()
            t["line"] = 0.5 if mk == "anytime_td" else proxy_line(f, col).reindex(t.index)
            t = t[t.line.notna()]
            if t.empty:
                continue
            mu = m.mean(t)
            # la misma proyeccion sin el factor de clima, para aislar lo que aporta
            mu0 = mu / m.factor(t, "clima_")
            t["p_model"] = [m.p_over(a, l)[0] for a, l in zip(mu, t.line)]
            t["p_nowx"] = [m.p_over(a, l)[0] for a, l in zip(mu0, t.line)]
            t["y"] = (t[col] > t.line).astype(int)
            t["market"] = mk
            t["mu"] = mu
            rows.append(t[["season", "week", "game_id", "player_id", "player_display_name", "market", "line",
                           "mu", "p_model", "p_nowx", "y", col, "wet", "wind_mph", "indoor"]].rename(columns={col: "actual"}))
        print(f"{s} ok", flush=True)
    r = pd.concat(rows, ignore_index=True)
    # V3 (solo mercados que V3 soportaba con linea proxy)
    v3 = []
    for mk in r.market.unique():
        col = MARKETS[mk][0]
        sub = r[r.market == mk]
        line = pd.Series(np.nan, index=f.index)
        key = f.set_index(["game_id", "player_id"]).index
        lk = sub.set_index(["game_id", "player_id"]).line
        line[:] = lk.reindex(key).to_numpy()
        p = v3_prob(f, col, line)
        tmp = pd.DataFrame({"game_id": f.game_id, "player_id": f.player_id, "p_v3": p})
        v3.append(sub[["game_id", "player_id"]].assign(market=mk).merge(tmp, on=["game_id", "player_id"], how="left"))
    r = r.merge(pd.concat(v3), on=["game_id", "player_id", "market"], how="left")
    return r


def refresh_season(season: int) -> pd.DataFrame:
    """Rehace solo una temporada (~10 s) y conserva las demas. Lo usa la actualizacion
    semanal para que el historial de props no se quede en la ultima corrida completa."""
    path = RESULTS / "backtest" / "props_predictions.parquet"
    new = run(seasons=(season,))
    if path.exists():
        old = pd.read_parquet(path)
        new = pd.concat([old[old.season != season], new], ignore_index=True)
    return new


def score(r: pd.DataFrame) -> pd.DataFrame:
    def ll(p, y):
        p = np.clip(p, 1e-4, 1 - 1e-4)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    out = []
    for (mk, subset), d in [((mk, "todos"), d) for mk, d in r.groupby("market")] + \
                           [((mk, "mojado/viento"), d[(d.wet > 0) | (d.wind_mph >= 15)]) for mk, d in r.groupby("market")]:
        d = d.dropna(subset=["p_v3"])
        if len(d) < 30:
            continue
        out.append({"mercado": mk, "subset": subset, "n": len(d),
                    "brier_modelo": float(((d.p_model - d.y) ** 2).mean()),
                    "brier_sin_clima": float(((d.p_nowx - d.y) ** 2).mean()),
                    "brier_v3": float(((d.p_v3 - d.y) ** 2).mean()),
                    "logloss_modelo": ll(d.p_model, d.y), "logloss_v3": ll(d.p_v3, d.y),
                    "p_media_modelo": float(d.p_model.mean()), "freq_real": float(d.y.mean())})
    return pd.DataFrame(out)


def main():
    r = run()
    out = RESULTS / "backtest"
    out.mkdir(parents=True, exist_ok=True)
    r.to_parquet(out / "props_predictions.parquet", index=False)
    s = score(r)
    s.to_csv(out / "props_scores.csv", index=False)
    r["bin"] = pd.cut(r.p_model, np.linspace(0, 1, 11))
    cal = r.groupby("bin", observed=True).agg(n=("y", "size"), predicho=("p_model", "mean"), real=("y", "mean"))
    cal.to_csv(out / "props_calibration.csv")
    print(s.round(4).to_string())
    print(cal.round(3).to_string())


if __name__ == "__main__":
    main()

"""Historial de picks: que dijo el modelo antes de cada partido y que paso.

Hay dos origenes, y cada fila dice de cual viene (columna `origen`):

  guardado      El pick se escribio en results/history/ ANTES del partido, con la
                linea y el pronostico del clima de ese momento. Lo hace la
                actualizacion automatica (cli.update -> save_upcoming).
  reconstruido  Para los partidos anteriores a que existiera ese registro. Usa las
                predicciones walk-forward del backtest, que solo conocen partidos
                previos a cada semana. Dos diferencias con apostar en vivo: usa la
                linea de cierre y el clima observado en lugar del pronostico.

Si un partido tiene las dos versiones, vale la guardada.

En cada partido se califican los tres picks que muestra la app (ganador, spread y
total), siempre del lado con mayor probabilidad. En props, el lado mas probable
contra la linea de referencia (mediana de los ultimos 8 partidos, a x.5).
"""
import numpy as np
import pandas as pd

from .config import PROCESSED, RAW, RESULTS
from .odds import american_to_decimal

DIR = RESULTS / "history"
RECON = DIR / "reconstructed.parquet"
GAME_LOG = DIR / "game_log.parquet"
PROPS_LOG = DIR / "props_log.parquet"
FIRST_HISTORY_SEASON = 2022

# Mismos cortes que las etiquetas de confianza de las tarjetas (ui_text.conf_label).
LEVELS = ["Alta", "Media", "Baja"]
LEVEL_RANGE = {"Alta": "65% o más", "Media": "55 a 65%", "Baja": "menos de 55%"}


def level(p: float) -> str:
    return "Alta" if p >= 0.65 else "Media" if p >= 0.55 else "Baja"


def _dec(odds) -> float:
    return american_to_decimal(odds) if pd.notna(odds) else np.nan


# ------------------------------------------------------------------ partidos
def game_rows(priced: pd.DataFrame) -> pd.DataFrame:
    """Los tres picks de cada partido, uno por fila, desde la salida de price_games."""
    rows = []
    for r in priced.to_dict("records"):
        base = {k: r[k] for k in ("game_id", "season", "week", "kickoff_utc", "home_team", "away_team")}
        ph = r["p_home_win"]
        home = ph >= 0.5
        rows.append({**base, "market": "ganador", "side": r["home_team"] if home else r["away_team"], "line": np.nan,
                     "p": ph if home else 1 - ph, "dec": _dec(r["home_moneyline"] if home else r["away_moneyline"])})
        if pd.notna(r.get("p_home_cover")):
            home = r["p_home_cover"] >= r["p_away_cover"]
            rows.append({**base, "market": "spread", "side": r["home_team"] if home else r["away_team"],
                         "line": -r["spread_line"] if home else r["spread_line"],
                         "p": max(r["p_home_cover"], r["p_away_cover"]),
                         "dec": _dec(r["home_spread_odds"] if home else r["away_spread_odds"])})
        if pd.notna(r.get("p_over")):
            over = r["p_over"] >= r["p_under"]
            rows.append({**base, "market": "total", "side": "Over" if over else "Under", "line": r["total_line"],
                         "p": max(r["p_over"], r["p_under"]), "dec": _dec(r["over_odds"] if over else r["under_odds"])})
    return pd.DataFrame(rows)


def grade_games(rows: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Agrega marcador y `gano` (1 acierto, 0 fallo, NaN si quedo en la linea)."""
    sc = games.loc[games.played, ["game_id", "home_score", "away_score"]]
    d = rows.merge(sc, on="game_id", how="inner")
    margin = np.where(d.side == d.home_team, d.home_score - d.away_score, d.away_score - d.home_score)
    total = d.home_score + d.away_score
    diff = np.select([d.market == "ganador", d.market == "spread", d.side == "Over"],
                     [margin, margin + d.line, total - d.line], d.line - total)
    d["gano"] = np.where(diff > 0, 1.0, np.where(diff < 0, 0.0, np.nan))
    d["nivel"] = d.p.map(level)
    return d


def build_reconstructed(games: pd.DataFrame, bt: pd.DataFrame, first=FIRST_HISTORY_SEASON) -> pd.DataFrame:
    """Vuelve a poner precio a cada semana jugada, solo con lo anterior a esa semana."""
    from .predict import price_games
    out = []
    lined = bt.dropna(subset=["spread_line", "total_line"])
    for _, wk in lined[lined.season >= first].groupby(["season", "week"]):
        priced, _ = price_games(wk, bt, wk.kickoff_utc.min().normalize())
        out.append(game_rows(priced))
    r = pd.concat(out, ignore_index=True)
    DIR.mkdir(parents=True, exist_ok=True)
    r.to_parquet(RECON, index=False)
    return r


def load_games(games: pd.DataFrame, bt: pd.DataFrame) -> pd.DataFrame:
    rec = pd.read_parquet(RECON) if RECON.exists() else build_reconstructed(games, bt)
    rec = rec.assign(origen="reconstruido")
    if GAME_LOG.exists():
        log = pd.read_parquet(GAME_LOG).assign(origen="guardado")
        rec = pd.concat([log, rec[~rec.game_id.isin(log.game_id)]], ignore_index=True)
    return grade_games(rec, games).sort_values(["kickoff_utc", "game_id"], ascending=False, ignore_index=True)


# --------------------------------------------------------------------- props
PROP_COLS = ["game_id", "season", "week", "player_id", "player_display_name", "market", "line", "p_over"]


def grade_props(rows: pd.DataFrame, actual: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """rows: PROP_COLS + origen. actual: game_id, player_id, market, actual."""
    d = rows.merge(actual, on=["game_id", "player_id", "market"], how="inner").dropna(subset=["actual"])
    d = d.merge(games[["game_id", "kickoff_utc", "home_team", "away_team"]], on="game_id")
    over = d.p_over >= 0.5
    d["side"] = np.where(over, "Over", "Under")
    d["p"] = np.where(over, d.p_over, 1 - d.p_over)
    # "No anota TD" acierta ~76% y casi nadie lo juega: llenaria el nivel alto de aciertos faciles.
    d = d[~((d.market == "anytime_td") & (d.side == "Under"))].copy()
    d["gano"] = ((d.actual > d.line) == (d.side == "Over")).astype(float)
    d["nivel"] = d.p.map(level)
    return d.sort_values(["kickoff_utc", "p"], ascending=False, ignore_index=True)


def load_props(games: pd.DataFrame, pg: pd.DataFrame) -> pd.DataFrame:
    from .models.props_model import MARKETS
    bt = pd.read_parquet(RESULTS / "backtest" / "props_predictions.parquet").rename(columns={"p_model": "p_over"})
    rows = bt[PROP_COLS].assign(origen="reconstruido")
    actual = bt[["game_id", "player_id", "market", "actual"]]
    if PROPS_LOG.exists():
        log = pd.read_parquet(PROPS_LOG)[PROP_COLS].assign(origen="guardado")
        rows = pd.concat([log, rows[~rows.game_id.isin(log.game_id)]], ignore_index=True)
        # resultados de los picks guardados: salen de las stats, no del backtest
        box = pg[pg.game_id.isin(log.game_id)]
        real = [box[["game_id", "player_id"]].assign(market=mk, actual=box[MARKETS[mk][0]])
                for mk in log.market.unique()]
        actual = pd.concat([actual[~actual.game_id.isin(log.game_id)], *real], ignore_index=True)
    return grade_props(rows, actual, games)


# ------------------------------------------------------------------- resumen
def summary(d: pd.DataFrame) -> dict:
    """Por nivel: aciertos, total, % real, % que esperaba el modelo y ganancia media
    por cada $100 apostados a la cuota de cierre (solo si hay cuotas)."""
    out = {}
    for lv in LEVELS:
        x = d[(d.nivel == lv) & d.gano.notna()]
        s = {"n": len(x), "ok": int(x.gano.sum()), "pct": x.gano.mean(), "esperado": x.p.mean(), "retorno": np.nan}
        # los que quedaron en la linea devuelven la apuesta: cuentan como 0
        y = d[(d.nivel == lv) & d.dec.notna()] if "dec" in d else []
        if len(y):
            s["retorno"] = 100 * np.where(y.gano.isna(), 0, np.where(y.gano == 1, y.dec - 1, -1)).mean()
        out[lv] = s
    return out


# ------------------------------------------------------- guardar antes de jugar
def merge_log(old: pd.DataFrame | None, new: pd.DataFrame, now: pd.Timestamp, keys: list[str]) -> pd.DataFrame:
    """Reemplaza los picks de partidos que NO han empezado; los demas no se tocan."""
    new = new[new.kickoff_utc > now]
    if old is None or old.empty:
        return new.reset_index(drop=True)
    keep = old[(old.kickoff_utc <= now) | ~old.game_id.isin(new.game_id)]
    return pd.concat([keep, new], ignore_index=True).drop_duplicates(keys, keep="last", ignore_index=True)


def props_rows(proj: pd.DataFrame, models: dict, pg: pd.DataFrame, target: pd.DataFrame) -> pd.DataFrame:
    """Probabilidad de cada prop contra la misma linea de referencia que el backtest."""
    from .models.props_model import MARKETS
    h = pg[pg.kickoff_utc < target.kickoff_utc.min()].sort_values("kickoff_utc")
    last8 = {pid: d for pid, d in h.groupby("player_id").tail(8).groupby("player_id")}
    info = target.set_index("game_id")
    rows = []
    for r in proj.itertuples():
        if r.market == "anytime_td":
            line = 0.5
        else:
            v = last8[r.player_id][MARKETS[r.market][0]].dropna() if r.player_id in last8 else []
            if len(v) < 4:
                continue
            line = float(np.floor(np.median(v)) + 0.5)
        g = info.loc[r.game_id]
        rows.append({"game_id": r.game_id, "season": int(g.season), "week": int(g.week), "kickoff_utc": g.kickoff_utc,
                     "player_id": r.player_id, "player_display_name": r.player_display_name, "market": r.market,
                     "line": line, "p_over": models[r.market].p_over(float(r.proj), line)[0]})
    return pd.DataFrame(rows, columns=[*PROP_COLS, "kickoff_utc"])


def save_upcoming(now=None, log=print, days: int = 7) -> None:
    """Escribe los picks de los partidos de los proximos `days` dias que ya tienen linea."""
    from . import predict as P
    from .data.stadiums import stadium_table
    from .data.weather import forecast_for_games

    now = pd.Timestamp(now) if now is not None else pd.Timestamp.now("UTC").tz_localize(None)
    g, tg, pg = P.load()
    t = g[~g.played & (g.kickoff_utc > now) & (g.kickoff_utc <= now + pd.Timedelta(days=days)) & g.spread_line.notna()]
    if t.empty:
        log("sin partidos proximos con linea: no hay picks que guardar")
        return
    bt = pd.read_parquet(RESULTS / "backtest" / "game_predictions.parquet")
    inj = sorted((RAW / "injuries").glob("injuries_*.parquet"))
    ros = sorted((RAW / "rosters").glob("roster_weekly_*.parquet"))
    inj = pd.read_parquet(inj[-1]) if inj else None
    ros = pd.read_parquet(ros[-1]) if ros else None
    DIR.mkdir(parents=True, exist_ok=True)
    games, props = [], []
    for _, wk in t.groupby(["season", "week"]):  # las proyecciones suponen una sola semana
        wx = forecast_for_games(wk[["game_id", "stadium_id", "gameday", "gametime", "roof"]], stadium_table())
        wx = wx[~wx.source.astype(str).str.startswith("error")]
        day = now.normalize()
        priced, _, _ = P.game_picks(g, tg, wk, wx, bt, now=day)
        games.append(game_rows(priced))
        proj, models = P.props_projections(pg, g, wk, wx, inj, now=day, rosters=ros)
        props.append(props_rows(proj, models, pg, wk))
    for path, new, keys in [(GAME_LOG, pd.concat(games, ignore_index=True), ["game_id", "market"]),
                            (PROPS_LOG, pd.concat(props, ignore_index=True), ["game_id", "player_id", "market"])]:
        old = pd.read_parquet(path) if path.exists() else None
        merge_log(old, new.assign(guardado_utc=now), now, keys).to_parquet(path, index=False)
    log(f"picks guardados de {len(t)} partidos")

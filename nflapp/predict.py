"""Pipeline de la jornada: ratings + clima pronosticado + mercado -> picks.

Flujo:
  1. Ajusta el modelo de partido con todo lo jugado antes de hoy.
  2. Ajusta los ajustadores de mercado (spread/total) con el backtest guardado.
  3. Trae el pronostico del clima por estadio (Open-Meteo) para cada partido.
  4. Linea justa = linea de mercado + lam*(modelo - mercado) + w . clima.
  5. Probabilidades con distribuciones de numeros clave -> EV por lado.
  6. Props: proyeccion + distribucion por jugador, con el mismo clima.
"""
from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
import pandas as pd

from .config import PROCESSED, RESULTS
from .data.stadiums import stadium_table
from .data.weather import forecast_for_games, INDOOR_ROOFS
from .models.distributions import KeyNumberDist
from .models.game_model import GameModel, GameConfig
from .models.market_model import MarketAdjuster
from .models.props_model import add_features, fit_all, eligible, MARKETS
from .models.weather_effects import weather_matrix
from .odds import no_vig, ev, kelly, american_to_decimal, fair_decimal

BEST_CONFIG = GameConfig(alpha=4, half_life=0.4, years=3, w_epa=0.5)
WX_COLS = ["indoor", "temp_f", "wind_mph", "precip_in", "rain_level", "snow", "wet"]


def load():
    g = pd.read_parquet(PROCESSED / "games.parquet")
    tg = pd.read_parquet(PROCESSED / "team_games.parquet")
    pg = pd.read_parquet(PROCESSED / "player_games.parquet")
    return g, tg, pg


def upcoming(g: pd.DataFrame, season=None, week=None) -> pd.DataFrame:
    u = g[~g.played]
    if season is None:
        first = u.sort_values("kickoff_utc").iloc[0]
        season, week = first.season, first.week
    return g[(g.season == season) & (g.week == week)].copy()


def resolve_roof(target: pd.DataFrame, wx: pd.DataFrame) -> pd.DataFrame:
    """Techos retractiles: si el pronostico trae lluvia o frio, asumimos cerrado."""
    st = stadium_table().set_index("stadium_id").default_roof
    t = target.merge(wx, on="game_id", how="left", suffixes=("_obs", ""))
    retract = t.stadium_id.map(st).eq("retractable") & t.roof.isna()
    bad = (t.wet.fillna(0) > 0.3) | (t.temp_f.fillna(70) < 50)
    t.loc[retract & bad, WX_COLS] = [1, 70.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    t.loc[t.roof.isin(INDOOR_ROOFS), WX_COLS] = [1, 70.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    return t


def fit_sigma_ml(p: pd.DataFrame) -> float:
    """sigma de la conversion spread -> P(ganar), por maxima verosimilitud:
    P(local gana) = Phi(spread / sigma). Sale ~11.2, mas estrecho que la sigma del
    margen (~13): en partidos muy desiguales los favoritos ganan mas seguido de lo
    que sugiere una normal ancha (ver backtest: favoritos de 14+ ganan ~91%)."""
    from scipy.optimize import minimize_scalar
    from scipy.special import ndtr
    q = p[p.home_margin != 0]
    y, s = (q.home_margin > 0).to_numpy(), q.spread_line.to_numpy()
    nll = lambda sg: -np.mean(y * np.log(ndtr(s / sg)) + (1 - y) * np.log(1 - ndtr(s / sg)))
    return float(minimize_scalar(nll, bounds=(8, 20), method="bounded").x)


def fit_distributions(bt: pd.DataFrame):
    p = bt.dropna(subset=["spread_line", "total_line"])
    margin = KeyNumberDist.fit(p.spread_line, p.home_margin, sigma=13.2, lo=-60, hi=60)
    total = KeyNumberDist.fit(p.total_line, p.game_total, sigma=13.6, lo=0, hi=110)
    return margin, total


def market_shift(dist: KeyNumberDist, line: float, odds_a: float, odds_b: float) -> float:
    """Diferencia entre la linea justa que implican las cuotas (sin vig) y la publicada."""
    if not np.isfinite([line, odds_a, odds_b]).all():
        return 0.0
    p = no_vig(american_to_decimal(odds_a), american_to_decimal(odds_b))[0]
    return dist.implied_mu(line, p) - line


def game_picks(g, tg, target, weather: pd.DataFrame | None, bt: pd.DataFrame, now=None):
    now = pd.Timestamp(now or target.kickoff_utc.min()).normalize()
    gm = GameModel(BEST_CONFIG).fit(tg, now)
    t = target.copy()
    if weather is not None and len(weather):
        t = resolve_roof(t.drop(columns=[c for c in WX_COLS if c in t]), weather)
    out, meta = price_games(gm.predict(t), bt, now)
    return out, gm, {"model": gm.info(), **meta}


def price_games(pred: pd.DataFrame, bt: pd.DataFrame, now) -> tuple[pd.DataFrame, dict]:
    """De la prediccion del modelo a probabilidades y EV por mercado.

    Va aparte de game_picks porque el historial (history.py) la usa con las
    predicciones ya guardadas del backtest: asi un pick de la semana 5 se calcula
    con las mismas formulas que uno de esta semana, y solo con partidos previos a `now`.
    """
    # ajustadores de mercado entrenados con todo el backtest
    hist = bt.dropna(subset=["spread_line", "total_line"])
    hist = hist[hist.kickoff_utc < now]
    pred = pred.copy()
    wxh = weather_matrix(hist)
    adj_t = MarketAdjuster.fit(hist.model_total, hist.total_line, hist.game_total, wxh)
    adj_s = MarketAdjuster.fit(hist.model_margin, hist.spread_line, hist.home_margin, wxh, use_weather=False)
    dm, dt = fit_distributions(hist)
    sigma_ml = fit_sigma_ml(hist)
    wx = weather_matrix(pred)
    has_t, has_s = pred.total_line.notna(), pred.spread_line.notna()
    pred["fair_total"] = np.where(has_t, adj_t.adjust(pred.model_total, pred.total_line.fillna(0), wx), pred.model_total)
    pred["fair_margin"] = np.where(has_s, adj_s.adjust(pred.model_margin, pred.spread_line.fillna(0), wx), pred.model_margin)
    pred["weather_adj_total"] = wx @ adj_t.w
    # Cuotas disparejas: la linea justa del mercado no es la publicada (ver implied_mu).
    # Sin esto, cada +3 a +110 aparecia como "ventaja" de 4% aunque no hubiera ninguna.
    pred["spread_shift"] = [market_shift(dm, *x) for x in zip(pred.spread_line, pred.home_spread_odds, pred.away_spread_odds)]
    pred["fair_margin"] += pred.spread_shift
    pred["fair_total"] += [market_shift(dt, *x) for x in zip(pred.total_line, pred.over_odds, pred.under_odds)]
    rows = []
    for r in pred.itertuples():
        d = {"game_id": r.game_id}
        if np.isfinite(r.spread_line):
            win, push, loss = dm.p_cover(r.fair_margin, r.spread_line)
            d.update(p_home_cover=win, p_away_cover=loss, p_spread_push=push)
            for side, p, q, odds in [("home", win, push, r.home_spread_odds), ("away", loss, push, r.away_spread_odds)]:
                dec = american_to_decimal(odds) if np.isfinite(odds) else 1.909
                d[f"ev_{side}_spread"] = ev(p, dec, q)
        if np.isfinite(r.total_line):
            over, push, under = dt.p_over(r.fair_total, r.total_line)
            d.update(p_over=over, p_under=under, p_total_push=push)
            for side, p, odds in [("over", over, r.over_odds), ("under", under, r.under_odds)]:
                dec = american_to_decimal(odds) if np.isfinite(odds) else 1.909
                d[f"ev_{side}"] = ev(p, dec, push)
        from scipy.special import ndtr, ndtri
        ph = float(ndtr(r.fair_margin / sigma_ml))
        if np.isfinite(r.home_moneyline) and np.isfinite(r.away_moneyline):
            dh, da = american_to_decimal(r.home_moneyline), american_to_decimal(r.away_moneyline)
            pm = no_vig(dh, da)[0]
            d["market_p_home"] = pm
            # Partimos de la prob. del propio mercado de ML (sin vig) y solo la movemos
            # por lo que NUESTRA linea justa se separa del spread del mercado. Si no
            # hacemos esto, cualquier pequena diferencia entre el mercado de spread y el
            # de ML (o el error de convertir spread->prob.) aparece como "ventaja" falsa.
            if np.isfinite(r.spread_line):
                ph = float(ndtr(ndtri(np.clip(pm, 1e-4, 1 - 1e-4)) + (r.fair_margin - r.spread_line - r.spread_shift) / sigma_ml))
            d["ev_home_ml"], d["ev_away_ml"] = ev(ph, dh), ev(1 - ph, da)
        d["p_home_win"] = ph
        rows.append(d)
    out = pred.merge(pd.DataFrame(rows), on="game_id")
    meta = {"market_total": adj_t.explain(), "market_spread": adj_s.explain(),
            "dist_margin": dm, "dist_total": dt, "sigma_ml": sigma_ml}
    return out, meta


# ---------------------------------------------------------------------- props
# Un QB sin historial como titular hereda el volumen de pase reciente de su equipo con
# este descuento: lo que rindieron 771 titulares asi en 2012-2026 frente a su equipo.
BACKUP_FACTOR = {"attempts": 0.91, "completions": 0.89, "passing_yards": 0.87, "passing_tds": 0.78}
MIN_QB_ATT = 20


def expected_qbs(target: pd.DataFrame) -> dict:
    """{equipo: player_id} con el titular anunciado (nflverse lo publica en games.csv)."""
    return {**dict(zip(target.home_team, target.home_qb_id)), **dict(zip(target.away_team, target.away_qb_id))}


def pick_starters(last: pd.DataFrame, hist: pd.DataFrame, target: pd.DataFrame, g: pd.DataFrame,
                  injuries: pd.DataFrame | None, rosters: pd.DataFrame | None) -> pd.DataFrame:
    """Deja un solo QB por equipo: el titular anunciado, salvo que este descartado.

    Antes se tomaba al que mas pases lanzo el partido anterior, y eso fallaba justo
    cuando importa: titular que regresa de lesion o suplente anunciado el lunes.
    El anuncio pesa mas que un "Out" de la semana PASADA, pero no mas que el
    reporte de lesiones de esta semana ni que estar en la lista de reserva.
    """
    from .availability import HIDE_BELOW, P_STATUS, ROSTER_OUT

    season, week = int(target.season.iloc[0]), int(target.week.iloc[0])
    status, roster = {}, pd.DataFrame()
    if injuries is not None and len(injuries):
        cur = injuries[(injuries.season == season) & (injuries.week == week)]
        status = dict(zip(cur.gsis_id, cur.report_status))
    if rosters is not None and len(rosters):
        ro = rosters[(rosters.season == season) & (rosters.week <= week)].sort_values("week")
        roster = ro.groupby("gsis_id").tail(1).set_index("gsis_id")
    names = {**dict(zip(g.home_qb_id, g.home_qb_name)), **dict(zip(g.away_qb_id, g.away_qb_name))}
    last_gid = hist.sort_values("kickoff_utc").groupby("team").game_id.last()
    att = hist.set_index(["player_id", "game_id"]).attempts.to_dict()

    qbs = last[last.position == "QB"]
    keep = []
    for team, pid in expected_qbs(target).items():
        grp = qbs[qbs.team == team]
        out = isinstance(pid, str) and (P_STATUS.get(status.get(pid), 1.0) < HIDE_BELOW or
                                        (pid in roster.index and roster.at[pid, "status"] in ROSTER_OUT))
        if isinstance(pid, str) and not out:
            row = qbs[qbs.player_id == pid].head(1)
            if row.empty:  # no ha jugado en los ultimos 60 dias
                row = pd.DataFrame([{"player_id": pid, "player_display_name": names.get(pid, pid), "position": "QB",
                                     "motivo": ""}])
            doubt = P_STATUS.get(status.get(pid), 1.0)
            prev_out = pid not in status and len(grp) and (grp[grp.player_id == pid].p_play < HIDE_BELOW).any()
            row = row.assign(team=team, p_play=0.75 if prev_out else doubt)
            row["motivo"] = "anunciado como titular; viene de lesión" if prev_out else ("en duda" if doubt < 1 else "")
        else:
            row = grp[(grp.p_play >= HIDE_BELOW) & (grp.player_id != pid)]
            row = row.assign(_a=[att.get((p, last_gid.get(team)), 0) or 0 for p in row.player_id])
            row = row.sort_values("_a", ascending=False).head(1).drop(columns="_a")
        keep.append(row)
    return pd.concat([last[last.position != "QB"], *keep], ignore_index=True)


def inherit_team_volume(cur: pd.DataFrame, hist: pd.DataFrame) -> pd.DataFrame:
    """Titular con poco historial: usa el volumen de pase reciente del equipo x BACKUP_FACTOR."""
    cols = list(BACKUP_FACTOR)
    tq = hist[hist.position == "QB"].groupby(["team", "kickoff_utc"])[cols].sum().reset_index()
    team = tq.sort_values("kickoff_utc").groupby("team")[cols].apply(lambda d: d.ewm(halflife=8).mean().iloc[-1])
    for i in cur.index[(cur.pos == "QB") & ((cur.n_prev < 3) | (cur.ewm_attempts.fillna(0) < MIN_QB_ATT))]:
        if cur.at[i, "team"] not in team.index:
            continue
        for c, f in BACKUP_FACTOR.items():
            cur.at[i, f"ewm_{c}"] = cur.at[i, f"lng_{c}"] = f * team.at[cur.at[i, "team"], c]
        cur.at[i, "ewm_attempts"] = max(cur.at[i, "ewm_attempts"], MIN_QB_ATT)  # es titular: entra al filtro
        cur.at[i, "n_eff"] = 8.0
        cur.at[i, "n_prev"] = max(cur.at[i, "n_prev"], 8)
        cur.at[i, "days_since"] = 0
        cur.at[i, "nota_bajas"] = "titular con poco historial"
    return cur


def props_projections(pg, g, target, weather: pd.DataFrame | None, injuries: pd.DataFrame | None = None,
                      now=None, rosters: pd.DataFrame | None = None):
    """Proyecciones de props de la jornada con disponibilidad y reparto de volumen.

    Pasos:
      1. Candidatos: jugadores con actividad en los ultimos 60 dias.
      2. Disponibilidad (availability.py): roster, lesiones, actividad -> p_play.
      3. Features y modelo por mercado (props_model.py).
      4. QB: el titular anunciado; si tiene poco historial hereda el volumen del equipo.
         Las bajas y el cambio de QB son variables del modelo (miss_*, qb_delta), con
         coeficientes estimados en la historia.
      5. Descomposicion para la tabla: proyeccion = prom. 12 x tendencia x
         partido (rival + puntos esperados) x clima x bajas.
    """
    from .availability import availability, HIDE_BELOW

    now = pd.Timestamp(now or target.kickoff_utc.min()).normalize()
    t = target.copy()
    if weather is not None and len(weather):
        t = resolve_roof(t.drop(columns=[c for c in WX_COLS if c in t]), weather)
    season, week = int(t.season.iloc[0]), int(t.week.iloc[0])
    hist = pg[pg.kickoff_utc < now]
    last = hist.sort_values("kickoff_utc").groupby("player_id").tail(1)
    last = last[(now - last.kickoff_utc).dt.days <= 60]
    av = availability(last, hist, season, week, injuries, rosters)
    last = last.drop(columns=["team"]).merge(av, on="player_id")
    last = pick_starters(last, hist, t, g, injuries, rosters)
    fut = []
    for r in t.itertuples():
        for team, opp, home in [(r.home_team, r.away_team, 1), (r.away_team, r.home_team, 0)]:
            pl = last[last.team == team]
            if pl.empty:
                continue
            f = pl[["player_id", "player_display_name", "position", "team", "p_play", "motivo"]].copy()
            f["opponent_team"] = opp
            f["is_home"] = home
            f["game_id"], f["season"], f["week"], f["kickoff_utc"] = r.game_id, r.season, r.week, r.kickoff_utc
            f["home_team"], f["spread_line"], f["total_line"] = r.home_team, r.spread_line, r.total_line
            f["qb_delta"] = r.home_qb_delta if home else r.away_qb_delta
            for c in WX_COLS:
                f[c] = getattr(r, c)
            fut.append(f)
    fut = pd.concat(fut, ignore_index=True)
    feats = add_features(pd.concat([hist, fut], ignore_index=True))
    models = fit_all(feats[feats.kickoff_utc < now], now)
    cur = feats[feats.game_id.isin(t.game_id) & (feats.kickoff_utc >= now)].copy()
    # el reetiquetado de equipo (traspasos) ya viene en fut; prev_team puede diferir
    cur["prev_team"] = cur.team
    cur["p_play"] = cur.p_play.fillna(1.0)

    # ---- 4. titulares sin historial
    cur["nota_bajas"] = ""
    cur = inherit_team_volume(cur, hist)
    cur = cur[cur.p_play >= HIDE_BELOW]

    rows = []
    for mk, m in models.items():
        col = MARKETS[mk][0]
        e = cur[eligible(cur, mk)].copy()
        if e.empty:
            continue
        e["market"] = mk
        e["proj"] = m.mean(e)
        f_clima = m.factor(e, "clima_")
        e["proj_sin_clima"] = e.proj / f_clima
        e["f_clima"] = f_clima - 1
        e["f_bajas"] = m.factor(e, "bajas_") - 1
        base = m.base(e) * m.factor(e, "nivel_") * np.exp(m.coef["const"])
        rows.append(e.assign(_base=base))
    proj = pd.concat(rows, ignore_index=True)

    # ---- 5. historial reciente y descomposicion
    h = hist.sort_values("kickoff_utc")
    stat_of = {mk: MARKETS[mk][0] for mk in MARKETS}
    recent = h.groupby("player_id").tail(12)
    p12, l3 = {}, {}
    for mk, col in stat_of.items():
        if col in recent:
            p12[mk] = recent.groupby("player_id")[col].mean()
            l3[mk] = recent.groupby("player_id").tail(3).groupby("player_id")[col].mean()
    proj["prom12"] = [p12.get(mk, pd.Series(dtype=float)).get(pid, np.nan) for mk, pid in zip(proj.market, proj.player_id)]
    proj["ult3"] = [l3.get(mk, pd.Series(dtype=float)).get(pid, np.nan) for mk, pid in zip(proj.market, proj.player_id)]
    proj["f_tend"] = proj._base / proj.prom12.where(proj.prom12 > 0) - 1
    # un suplente que hereda volumen no tiene "tendencia": su promedio es de relevista
    proj.loc[proj.nota_bajas.fillna("").ne(""), "f_tend"] = np.nan
    q = []
    for mk, mu in zip(proj.market, proj.proj):
        q.append(models[mk].quantiles(mu))
    proj[["p10", "p25", "p50", "p75", "p90"]] = np.array(q)
    keep = ["game_id", "player_id", "player_display_name", "position", "team", "opponent_team", "market", "proj",
            "proj_sin_clima", "p10", "p25", "p50", "p75", "p90", "prom12", "ult3", "f_tend", "f_clima", "f_bajas",
            "p_play", "motivo", "nota_bajas", "wet", "wind_mph", "temp_f", "indoor"]
    proj = proj[keep].rename(columns={"motivo": "report_status"})
    return proj, models


def price_prop(models, market: str, proj: float, line: float, dec_over: float | None, dec_under: float | None):
    m = models[market]
    p_over, p_push = m.p_over(proj, line)
    p_under = 1 - p_over - p_push
    out = {"p_over": p_over, "p_under": p_under, "p_push": p_push,
           "fair_over": fair_decimal(p_over, p_push), "fair_under": fair_decimal(p_under, p_push)}
    if dec_over:
        out["ev_over"], out["kelly_over"] = ev(p_over, dec_over, p_push), kelly(p_over, dec_over, p_push)
    if dec_under:
        out["ev_under"], out["kelly_under"] = ev(p_under, dec_under, p_push), kelly(p_under, dec_under, p_push)
    if dec_over and dec_under:
        out["market_p_over_novig"] = no_vig(dec_over, dec_under)[0]
    return out


def price_book_lines(picks: pd.DataFrame, book_rows: pd.DataFrame, dm, dt) -> pd.DataFrame:
    """EV de cada precio de cada casa (line shopping). book_rows viene de
    odds.flatten_game_lines. Cada casa puede tener un punto distinto (-3 vs -2.5):
    recalculamos la probabilidad en SU punto con la distribucion de numeros clave."""
    if book_rows is None or book_rows.empty:
        return pd.DataFrame()
    p = picks.set_index(["home_team", "away_team"])
    out = []
    for r in book_rows.itertuples():
        key = (r.home_team, r.away_team)
        if key not in p.index:
            continue
        g = p.loc[key]
        if isinstance(g, pd.DataFrame):
            g = g.iloc[0]
        if r.market == "spreads" and r.point is not None:
            # point de la casa es del lado `side`; para el local: margen > -point
            line_home = -r.point if r.side == r.home_team else r.point
            win, push, loss = dm.p_cover(g.fair_margin, line_home)
            pw = win if r.side == r.home_team else loss
        elif r.market == "totals" and r.point is not None:
            over, push, under = dt.p_over(g.fair_total, r.point)
            pw = over if r.side == "over" else under
        elif r.market == "h2h":
            push = 0.0
            pw = g.p_home_win if r.side == r.home_team else 1 - g.p_home_win
        else:
            continue
        out.append({"game_id": g.game_id, "book": r.book, "market": r.market, "side": r.side, "point": r.point,
                    "decimal": r.decimal, "p_win": pw, "p_push": push, "ev": ev(pw, r.decimal, push),
                    "kelly_1/4": kelly(pw, r.decimal, push)})
    return pd.DataFrame(out).sort_values("ev", ascending=False)

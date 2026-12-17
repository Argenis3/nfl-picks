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


def game_picks(g, tg, target, weather: pd.DataFrame | None, bt: pd.DataFrame, now=None):
    now = pd.Timestamp(now or target.kickoff_utc.min()).normalize()
    gm = GameModel(BEST_CONFIG).fit(tg, now)
    t = target.copy()
    if weather is not None and len(weather):
        t = resolve_roof(t.drop(columns=[c for c in WX_COLS if c in t]), weather)
    pred = gm.predict(t)
    # ajustadores de mercado entrenados con todo el backtest
    hist = bt.dropna(subset=["spread_line", "total_line"])
    hist = hist[hist.kickoff_utc < now]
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
                ph = float(ndtr(ndtri(np.clip(pm, 1e-4, 1 - 1e-4)) + (r.fair_margin - r.spread_line) / sigma_ml))
            d["ev_home_ml"], d["ev_away_ml"] = ev(ph, dh), ev(1 - ph, da)
        d["p_home_win"] = ph
        rows.append(d)
    out = pred.merge(pd.DataFrame(rows), on="game_id")
    meta = {"model": gm.info(), "market_total": adj_t.explain(), "market_spread": adj_s.explain(),
            "dist_margin": dm, "dist_total": dt, "sigma_ml": sigma_ml}
    return out, gm, meta


# ---------------------------------------------------------------------- props
REC_MKTS = {"receiving_yards", "receptions"}
REDIST = 0.8   # fraccion del volumen de las bajas que absorben los jugadores que si juegan


def props_projections(pg, g, target, weather: pd.DataFrame | None, injuries: pd.DataFrame | None = None,
                      now=None, rosters: pd.DataFrame | None = None):
    """Proyecciones de props de la jornada con disponibilidad y reparto de volumen.

    Pasos:
      1. Candidatos: jugadores con actividad en los ultimos 60 dias.
      2. Disponibilidad (availability.py): roster, lesiones, actividad -> p_play.
      3. Features y modelo por mercado (props_model.py).
      4. "Bajas": el volumen (targets / acarreos) de los que no juegan se reparte
         entre los que si, en proporcion a su volumen. Si falta el QB titular, el
         suplente hereda el volumen de pase con un descuento y los receptores bajan.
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

    # ---- 4. bajas
    # Solo cuenta como "baja nueva" quien SI jugo el ultimo partido de su equipo: si ya
    # faltaba, su ausencia ya esta en el promedio reciente de sus companeros.
    last_gid = hist.sort_values("kickoff_utc").groupby("team").game_id.last()
    in_last = set(zip(hist.player_id, hist.game_id))
    cur["en_ultimo"] = [(p, last_gid.get(tm)) in in_last for p, tm in zip(cur.player_id, cur.team)]
    # Un solo QB por equipo: el que mas pases intento en el ultimo partido (si juega).
    last_att = hist.set_index(["player_id", "game_id"]).attempts.to_dict()
    cur["att_last"] = [last_att.get((p, last_gid.get(tm)), 0) or 0 for p, tm in zip(cur.player_id, cur.team)]
    cur["mult_rec"], cur["mult_rush"], cur["nota_bajas"] = 1.0, 1.0, ""
    active = cur.p_play >= HIDE_BELOW
    for team, grp in cur.groupby("team"):
        miss = 1 - grp.p_play
        for vol, col, pos in [("ewm_targets", "mult_rec", ["WR", "TE", "RB"]), ("ewm_carries", "mult_rush", ["RB"])]:
            gg = grp[grp.pos.isin(pos)]
            v = gg[vol].fillna(0)
            missing = float((v * (1 - gg.p_play) * gg.en_ultimo).sum())
            act = float((v * gg.p_play)[gg.p_play >= HIDE_BELOW].sum())
            if missing > 0.5 and act > 0:
                cur.loc[gg.index[gg.p_play >= HIDE_BELOW], col] *= min(1 + REDIST * missing / act, 1.6)
        # QB: el titular esperado es el que mas pases intento en el ultimo partido y juega.
        # Si es un suplente con poco historial, hereda el volumen de pase del QB con mas
        # volumen del equipo (x0.88: los suplentes rinden menos) y los receptores bajan 7%.
        qbs = grp[grp.pos == "QB"].sort_values(["att_last", "ewm_attempts"], ascending=False)
        avail = qbs[qbs.p_play >= HIDE_BELOW]
        if len(avail):
            qi = avail.index[0]
            src = qbs.sort_values("ewm_attempts", ascending=False).iloc[0]
            if (cur.at[qi, "ewm_attempts"] or 0) < 20 and src.name != qi and (src.ewm_attempts or 0) >= 20:
                for c in ["ewm_attempts", "ewm_completions", "ewm_passing_yards", "ewm_passing_tds"]:
                    cur.at[qi, c] = 0.88 * src[c]
                cur.at[qi, "n_eff"] = max(cur.at[qi, "n_eff"], 3.0)
                cur.at[qi, "n_prev"] = max(cur.at[qi, "n_prev"], 3)
                cur.at[qi, "nota_bajas"] = f"suplente de {src.player_display_name}"
                cur.loc[grp.index[grp.pos.isin(["WR", "TE", "RB"])], "mult_rec"] *= 0.93
        if len(qbs) and qbs.iloc[0].p_play < HIDE_BELOW and qbs.iloc[0].en_ultimo and len(avail) and \
                cur.at[avail.index[0], "nota_bajas"] == "":
            cur.loc[grp.index[grp.pos.isin(["WR", "TE", "RB"])], "mult_rec"] *= 0.93
            cur.at[avail.index[0], "nota_bajas"] = f"titular {qbs.iloc[0].player_display_name} fuera"
    cur = cur[cur.p_play >= HIDE_BELOW]
    # QB: dejar solo al titular esperado de cada equipo
    qb = cur[cur.pos == "QB"].sort_values(["att_last", "ewm_attempts"], ascending=False)
    cur.loc[qb.index, "prev_team"] = qb.team
    cur = cur.drop(qb.index.difference(qb.groupby("team").head(1).index))

    rows = []
    for mk, m in models.items():
        col = MARKETS[mk][0]
        e = cur[eligible(cur, mk)].copy()
        if e.empty:
            continue
        e["market"] = mk
        raw = np.asarray(m.mean(e), float)
        saved = dict(m.coef)
        for k in m.coef:
            if k.startswith("clima_"):
                m.coef[k] = 0.0
        nowx = np.asarray(m.mean(e), float)
        m.coef = saved
        mult = (e.mult_rec if mk in REC_MKTS else e.mult_rush if mk == "rushing_yards"
                else (e.mult_rec + e.mult_rush) / 2 if mk in ("rush_rec_yards", "anytime_td") else 1.0)
        e["proj"] = raw * mult
        e["proj_sin_clima"] = nowx * mult
        base = np.asarray(m.base(e), float)
        e["f_bajas"] = np.asarray(mult, float) * np.ones(len(e)) - 1
        e["f_clima"] = raw / nowx - 1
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
    proj.loc[proj.nota_bajas.fillna("").str.startswith("suplente"), "f_tend"] = np.nan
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

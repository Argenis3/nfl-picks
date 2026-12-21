"""Valor del QB titular: cuanto cambia un equipo cuando cambia su mariscal.

Los ratings de equipo (game_model.py) son un promedio de los ultimos meses, asi
que llevan "adentro" al QB que jugo esos partidos. Si el titular se lesiona, el
rating no se entera hasta varias semanas despues. Aqui medimos esa diferencia:

    valor(QB)  = EPA por jugada del QB (pase + captura + carrera), ponderado con
                 vida media de 2 anos y encogido hacia un QB de reemplazo:
                     (suma w*EPA + K*REEMPLAZO) / (suma w*jugadas + K)
                 Un novato sin historial vale REEMPLAZO, no el promedio de la liga.
    promedio   = el mismo valor, pero de los QBs que jugaron los partidos recientes
                 del equipo, con la misma vida media (0.4 anos) que usan los ratings.
    qb_delta   = (valor del titular de hoy - promedio) * 36 jugadas  -> puntos

qb_delta = 0 si juega el de siempre; -5 si entra un suplente malo.

Validacion walk-forward (parametros elegidos en 2016-2020, probados en 2021-2026):
el error del margen baja en general ~0.09 pts, y ~0.3 pts cuando |qb_delta| >= 4.
No alcanza para ganarle a la linea de cierre: el mercado ya sabe quien juega.
"""
import numpy as np
import pandas as pd

HALF_LIFE = 2.0       # anios, memoria del valor del QB
K_PLAYS = 150.0       # jugadas "de reemplazo" que se agregan a cada QB
REPLACEMENT = -0.05   # EPA por jugada de un QB de reemplazo
TEAM_HALF_LIFE = 0.4  # la misma vida media que GameConfig.half_life
PLAYS_PER_GAME = 36
YEAR = np.timedelta64(1, "D") * 365.25


def _value(hist: tuple | None, t: np.datetime64) -> float:
    if hist is None:
        return REPLACEMENT
    when, epa, plays = hist
    past = when < t
    if not past.any():
        return REPLACEMENT
    w = 0.5 ** ((t - when[past]) / YEAR / HALF_LIFE)
    return float(((w * epa[past]).sum() + K_PLAYS * REPLACEMENT) / ((w * plays[past]).sum() + K_PLAYS))


def add_qb_delta(games: pd.DataFrame, qb_stats: pd.DataFrame) -> pd.DataFrame:
    """Agrega home_qb_delta y away_qb_delta a games (jugados y pendientes).

    qb_stats: una fila por QB y partido con player_id, kickoff_utc, qb_epa, qb_plays.
    El titular sale de home_qb_id / away_qb_id de nflverse, que tambien trae el QB
    esperado de la proxima jornada. Si aun no lo publica, se supone el ultimo titular.
    Solo se usan jugadas anteriores al dia del partido.
    """
    q = qb_stats.dropna(subset=["qb_epa", "qb_plays"]).sort_values("kickoff_utc")
    hist = {pid: (d.kickoff_utc.to_numpy(), d.qb_epa.to_numpy(float), d.qb_plays.to_numpy(float))
            for pid, d in q.groupby("player_id")}
    long = pd.concat([
        games[["game_id", "kickoff_utc", f"{s}_team", f"{s}_qb_id"]]
        .set_axis(["game_id", "kickoff_utc", "team", "qb"], axis=1).assign(side=s) for s in ("home", "away")])
    long = long.sort_values(["team", "kickoff_utc"])
    long["qb"] = long.groupby("team").qb.ffill()
    delta = {}
    for _, d in long[long.qb.notna()].groupby("team"):
        when, qbs = d.kickoff_utc.to_numpy(), d.qb.to_numpy()
        gids, sides = d.game_id.to_numpy(), d.side.to_numpy()
        for i in range(1, len(d)):
            t = when[i].astype("datetime64[D]")
            lo = max(0, i - 40)
            vals = {p: _value(hist.get(p), t) for p in set(qbs[lo:i + 1])}
            w = 0.5 ** ((t - when[lo:i]) / YEAR / TEAM_HALF_LIFE)
            usual = (w * np.array([vals[p] for p in qbs[lo:i]])).sum() / w.sum()
            delta[(gids[i], sides[i])] = (vals[qbs[i]] - usual) * PLAYS_PER_GAME
    g = games.copy()
    for s in ("home", "away"):
        g[f"{s}_qb_delta"] = [delta.get((x, s), 0.0) for x in g.game_id]
    return g

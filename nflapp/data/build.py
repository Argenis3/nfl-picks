"""Construye los datasets procesados que usan todos los modelos.

Salidas en data/processed/:
  games.parquet        1 fila por partido: marcador, lineas de cierre, clima canonico.
  team_games.parquet   1 fila por equipo y partido (perspectiva ofensiva): puntos,
                       EPA, jugadas, ritmo, tasa de pase. La defensa es el espejo
                       (las filas del rival).
  player_games.parquet 1 fila por jugador y partido con las stats de props + clima.

Por que play-by-play y no solo marcadores: los puntos son una medida ruidosa
de la calidad (un fumble en la yarda 1 cambia 7 puntos). El EPA por jugada se
estabiliza mucho antes, asi que lo usamos como segunda senal para los ratings.
"""
import numpy as np
import pandas as pd

from ..config import RAW, PROCESSED, FIRST_SEASON, CURRENT_SEASON
from .schedule import read_games, TEAM_FIX
from .weather import build_game_weather, meteostat_game_weather
from ..models.qb import add_qb_delta

PBP_COLS = ["game_id", "posteam", "defteam", "play_type", "epa", "success", "pass", "rush",
            "yards_gained", "qb_dropback", "down", "wp", "half_seconds_remaining", "weather",
            "score_differential", "two_point_attempt"]


CACHE = RAW.parent / "cache"  # resumen por temporada del play-by-play (pocos KB)


def _aggregate_pbp(y: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    p = pd.read_parquet(RAW / "pbp" / f"pbp_{y}.parquet", columns=PBP_COLS)
    wx = p.groupby("game_id").weather.first().reset_index()
    p = p[p.play_type.isin(["pass", "run"]) & p.epa.notna() & p.posteam.notna()]
    for c in ["posteam", "defteam"]:
        p[c] = p[c].replace(TEAM_FIX)
    # "neutral": 20-80% de prob. de victoria y no en los ultimos 2 min de cada mitad.
    # Ahi la tasa de pase refleja la tendencia real del equipo, no el marcador.
    neutral = p.wp.between(0.2, 0.8) & (p.half_seconds_remaining > 120)
    p = p.assign(neutral=neutral, n_pass=neutral & (p["pass"] == 1), n_play=neutral,
                 pass_epa=p.epa * (p["pass"] == 1), rush_epa=p.epa * (p["rush"] == 1))
    agg = p.groupby(["game_id", "posteam", "defteam"]).agg(
        plays=("epa", "size"), epa=("epa", "sum"), success=("success", "mean"),
        pass_plays=("pass", "sum"), rush_plays=("rush", "sum"),
        pass_epa=("pass_epa", "sum"), rush_epa=("rush_epa", "sum"),
        neutral_pass=("n_pass", "sum"), neutral_plays=("n_play", "sum"),
    ).reset_index().rename(columns={"posteam": "team", "defteam": "opp"})
    return agg, wx


def load_pbp_team_games() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Por temporada: si existe el play-by-play crudo (~20 MB) lo resume y guarda el
    resumen en data/cache (~100 KB); si no existe, usa el resumen guardado. Asi una
    actualizacion semanal solo necesita bajar el play-by-play de la temporada actual."""
    CACHE.mkdir(parents=True, exist_ok=True)
    teams, wx = [], []
    for y in range(FIRST_SEASON, CURRENT_SEASON + 1):
        raw = RAW / "pbp" / f"pbp_{y}.parquet"
        ct, cw = CACHE / f"team_pbp_{y}.parquet", CACHE / f"pbp_weather_{y}.parquet"
        if raw.exists() and (not ct.exists() or raw.stat().st_mtime > ct.stat().st_mtime):
            agg, w = _aggregate_pbp(y)
            agg.to_parquet(ct, index=False)
            w.to_parquet(cw, index=False)
        if ct.exists():
            teams.append(pd.read_parquet(ct))
            wx.append(pd.read_parquet(cw))
    return pd.concat(teams, ignore_index=True), pd.concat(wx, ignore_index=True)


def load_meteostat():
    d = RAW / "weather_hist"
    if not (d / "games_weather.csv").exists():
        return None
    return meteostat_game_weather(pd.read_csv(d / "games.csv"), pd.read_csv(d / "games_weather.csv"))


def load_player_stats() -> pd.DataFrame:
    ps = []
    for f in sorted((RAW / "ps").glob("ps_*.parquet")):
        d = pd.read_parquet(f)
        ps.append(d[d.season_type.isin(["REG", "POST"])] if "season_type" in d else d)
    ps = pd.concat(ps, ignore_index=True)
    return ps[ps.game_id.notna()]


def qb_game_stats(ps: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """EPA y jugadas (pases, capturas y carreras) de cada QB por partido."""
    q = ps[ps.position == "QB"]
    q = pd.DataFrame({"player_id": q.player_id, "game_id": q.game_id,
                      "qb_epa": q.passing_epa.fillna(0) + q.rushing_epa.fillna(0),
                      "qb_plays": q.attempts.fillna(0) + q.sacks_suffered.fillna(0) + q.carries.fillna(0)})
    return q.merge(games[["game_id", "kickoff_utc"]], on="game_id")


def build(log=print):
    PROCESSED.mkdir(parents=True, exist_ok=True)
    games = read_games(RAW / "games.csv")
    games = games[games.season >= FIRST_SEASON].reset_index(drop=True)
    team_pbp, pbp_wx = load_pbp_team_games()
    log(f"play-by-play: {len(team_pbp)} filas equipo-partido")

    wx = build_game_weather(games, pbp_wx, load_meteostat())
    g = games.merge(wx, on="game_id", how="left", validate="one_to_one")
    g["neutral_site"] = (g.location == "Neutral").astype(int)
    g["home_margin"] = g.home_score - g.away_score
    g["game_total"] = g.home_score + g.away_score
    ps = load_player_stats()
    g = add_qb_delta(g, qb_game_stats(ps, g))
    g.to_parquet(PROCESSED / "games.parquet", index=False)
    log(f"games: {len(g)} partidos ({g.played.sum()} jugados); fuentes de clima: "
        f"{g.weather_source.value_counts().to_dict()}")

    # ---- equipo-partido (ofensiva). Incluye puntos y si juega de local.
    rows = []
    for side, opp in [("home", "away"), ("away", "home")]:
        r = g[["game_id", "season", "week", "gameday", "kickoff_utc", "played", f"{side}_team",
               f"{opp}_team", f"{side}_score", f"{opp}_score", "neutral_site", "indoor", "temp_f",
               "wind_mph", "precip_in", "rain_level", "snow", "wet"]].copy()
        r.columns = ["game_id", "season", "week", "gameday", "kickoff_utc", "played", "team", "opp",
                     "points", "points_allowed", "neutral_site", "indoor", "temp_f", "wind_mph",
                     "precip_in", "rain_level", "snow", "wet"]
        r["is_home"] = int(side == "home")
        rows.append(r)
    tg = pd.concat(rows, ignore_index=True)
    tg = tg.merge(team_pbp.drop(columns=["opp"]), on=["game_id", "team"], how="left")
    tg["epa_per_play"] = tg.epa / tg.plays
    tg["neutral_pass_rate"] = tg.neutral_pass / tg.neutral_plays.replace(0, np.nan)
    tg.sort_values(["kickoff_utc", "game_id", "is_home"]).to_parquet(PROCESSED / "team_games.parquet", index=False)
    log(f"team_games: {len(tg)} filas")

    # ---- jugador-partido
    keep = ["player_id", "player_display_name", "position", "season", "week", "game_id", "team",
            "opponent_team", "completions", "attempts", "passing_yards", "passing_tds",
            "passing_interceptions", "carries", "rushing_yards", "rushing_tds", "receptions",
            "targets", "receiving_yards", "receiving_air_yards", "receiving_tds", "target_share", "air_yards_share",
            "fg_made", "fg_att", "pat_made", "pat_att"]
    ps = ps[[c for c in keep if c in ps.columns]].copy()
    for c in ["team", "opponent_team"]:
        ps[c] = ps[c].replace(TEAM_FIX)
    ps = ps.merge(g[["game_id", "gameday", "kickoff_utc", "home_team", "indoor", "temp_f", "wind_mph",
                     "precip_in", "rain_level", "snow", "wet", "spread_line", "total_line", "home_qb_delta", "away_qb_delta"]],
                  on="game_id", how="inner")
    ps["is_home"] = (ps.team == ps.home_team).astype(int)
    ps["qb_delta"] = np.where(ps.is_home == 1, ps.home_qb_delta, ps.away_qb_delta)
    ps = ps.drop(columns=["home_qb_delta", "away_qb_delta"])
    ps["rush_rec_yards"] = ps.rushing_yards.fillna(0) + ps.receiving_yards.fillna(0)
    ps["pass_rush_yards"] = ps.passing_yards.fillna(0) + ps.rushing_yards.fillna(0)
    ps["anytime_td"] = ((ps.rushing_tds.fillna(0) + ps.receiving_tds.fillna(0)) > 0).astype(int)
    # pateador: puntos = 3*FG + PAT (los PAT dependen de los TD de su equipo)
    ps["kicking_points"] = 3 * ps.fg_made.fillna(0) + ps.pat_made.fillna(0)
    ps["kick_att"] = ps.fg_att.fillna(0) + ps.pat_att.fillna(0)
    ps["td_count"] = ps.rushing_tds.fillna(0) + ps.receiving_tds.fillna(0)
    ps.sort_values(["kickoff_utc", "player_id"]).to_parquet(PROCESSED / "player_games.parquet", index=False)
    log(f"player_games: {len(ps)} filas")
    return g, tg, ps


if __name__ == "__main__":
    build()

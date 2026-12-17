"""Calendario: lectura de games.csv de nflverse y hora de inicio en UTC."""
import pandas as pd

TEAM_FIX = {"OAK": "LV", "SD": "LAC", "STL": "LA"}  # franquicias reubicadas = mismo equipo
GAME_TYPES = ["REG", "WC", "DIV", "CON", "SB"]


def read_games(path) -> pd.DataFrame:
    g = pd.read_csv(path, low_memory=False)
    g = g[g.game_type.isin(GAME_TYPES)].copy()
    for c in ["home_team", "away_team"]:
        g[c] = g[c].replace(TEAM_FIX)
    g["gameday"] = pd.to_datetime(g.gameday)
    g["kickoff_utc"] = [kickoff_utc(d, t) for d, t in zip(g.gameday, g.gametime)]
    g["played"] = g.home_score.notna() & g.away_score.notna()
    # spread_line de nflverse = margen esperado del LOCAL (positivo = local favorito)
    return g.sort_values(["kickoff_utc", "game_id"]).reset_index(drop=True)


def kickoff_utc(gameday, gametime) -> pd.Timestamp:
    """gametime de nflverse esta en hora del Este (ET). Convertimos a UTC naive."""
    t = gametime if isinstance(gametime, str) and ":" in gametime else "13:00"
    local = pd.Timestamp(f"{pd.Timestamp(gameday).date()} {t}").tz_localize("America/New_York")
    return local.tz_convert("UTC").tz_localize(None)

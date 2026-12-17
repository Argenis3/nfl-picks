"""Descargas de datos publicos (sin API key).

Todo proviene de repositorios abiertos que ya resuelven el trabajo sucio:
  * nflverse/nfldata         -> calendario, marcadores, lineas de cierre, techo, viento, temp.
  * nflverse/nflverse-data   -> play-by-play con EPA (nflfastR) y estadisticas por jugador.
  * ThompsonJamesBliss/WeatherData -> clima horario historico (Meteostat) 2000-2020.
Las lineas en vivo y props vienen de The Odds API (requiere tu clave, ver odds.py).
"""
from pathlib import Path
from urllib.request import urlopen

from ..config import RAW, FIRST_SEASON, CURRENT_SEASON

GAMES_URL = "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"
PBP_URL = "https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{y}.parquet"
PS_URL = "https://github.com/nflverse/nflverse-data/releases/download/stats_player/stats_player_week_{y}.parquet"
ROSTER_URL = "https://github.com/nflverse/nflverse-data/releases/download/weekly_rosters/roster_weekly_{y}.parquet"
INJ_URL = "https://github.com/nflverse/nflverse-data/releases/download/injuries/injuries_{y}.parquet"
WX_URL = "https://raw.githubusercontent.com/ThompsonJamesBliss/WeatherData/master/data/{f}"


def _get(url: str, dest: Path, timeout: int = 300) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    with urlopen(url, timeout=timeout) as r:
        tmp.write_bytes(r.read())
    tmp.replace(dest)  # escritura atomica: nunca queda un archivo a medias
    return dest


def download_all(first=FIRST_SEASON, last=CURRENT_SEASON, only_current=False, log=print):
    """Descarga todo. Con only_current=True solo refresca la temporada en curso
    (lo que cambia cada semana) y el calendario."""
    _get(GAMES_URL, RAW / "games.csv"); log("calendario ok")
    for y in range(first, last + 1):
        have = (((RAW / "pbp" / f"pbp_{y}.parquet").exists() or (RAW.parent / "cache" / f"team_pbp_{y}.parquet").exists())
                and (RAW / "ps" / f"ps_{y}.parquet").exists())
        if only_current and have and y != last:
            continue  # temporadas pasadas ya descargadas no cambian
        _get(PBP_URL.format(y=y), RAW / "pbp" / f"pbp_{y}.parquet")
        _get(PS_URL.format(y=y), RAW / "ps" / f"ps_{y}.parquet")
        log(f"{y}: play-by-play y jugadores ok")
    try:
        _get(ROSTER_URL.format(y=last), RAW / "rosters" / f"roster_weekly_{last}.parquet"); log("rosters ok")
    except Exception as e:
        log(f"rosters no disponibles: {e}")
    try:
        _get(INJ_URL.format(y=last), RAW / "injuries" / f"injuries_{last}.parquet"); log("lesiones ok")
    except Exception as e:  # el archivo de lesiones a veces no existe al inicio de temporada
        log(f"lesiones no disponibles: {e}")
    if not only_current or not (RAW / "weather_hist" / "games_weather.csv").exists():
        for f in ["games.csv", "games_weather.csv"]:
            _get(WX_URL.format(f=f), RAW / "weather_hist" / f)
        log("clima historico ok")

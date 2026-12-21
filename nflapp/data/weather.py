"""Capa de clima: historico (para entrenar) y pronostico (para predecir).

Problema central: los modelos se entrenan con el clima *observado* en partidos
pasados, pero al apostar solo tenemos un *pronostico*. Por eso ambos caminos
terminan en las MISMAS variables, con las mismas unidades:

    indoor      1 si domo o techo cerrado (todo lo demas se anula)
    temp_f      temperatura en F
    wind_mph    viento sostenido en mph
    precip_in   lluvia/nieve media por hora durante el partido (pulgadas/h)
    rain_level  0 nada, 1 ligera, 2 moderada, 3 fuerte  (umbrales NWS por hora:
                ligera < 0.10 in/h, moderada 0.10-0.30, fuerte > 0.30)
    snow        1 si precipitacion en forma de nieve
    wet         1 si rain_level>=1 o snow (indicador simple de balon mojado)

En pronosticos, `rain_level` y `wet` pasan a ser *esperados*: se ponderan por la
probabilidad de precipitacion. Un 40% de lluvia moderada aporta wet=0.4, no 1.
Eso hace que el ajuste del modelo sea proporcional a la incertidumbre del
pronostico en vez de tratar "puede llover" como "llueve".

Fuentes historicas:
  * 2000-2020: ThompsonJamesBliss/WeatherData (Meteostat, horario, numerico).
  * todas las temporadas: campo `weather` de play-by-play de nflverse (texto,
    p.ej. "Light Rain Temp: 45 F ..."). Es mas pobre (subregistra lluvia), asi
    que el numerico tiene prioridad cuando existe.
Pronostico: Open-Meteo (gratis, sin API key). Se ejecuta en tu maquina.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timedelta
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import pandas as pd

INDOOR_ROOFS = {"dome", "closed"}
LIGHT, MODERATE = 0.10, 0.30  # pulgadas por hora (umbrales NWS)
GAME_HOURS = 3  # ventana de lluvia que nos importa: kickoff + 3 h


def rain_level_from_rate(rate_in_per_h: float) -> int:
    if not np.isfinite(rate_in_per_h) or rate_in_per_h <= 0.004:  # < 0.1 mm/h = traza
        return 0
    if rate_in_per_h < LIGHT:
        return 1
    if rate_in_per_h < MODERATE:
        return 2
    return 3


# --------------------------------------------------------------------------- texto
_TEXT_RULES = [
    (re.compile(r"heavy rain|thunder|storm|downpour", re.I), 3, 0),
    (re.compile(r"heavy snow|blizzard", re.I), 2, 1),
    (re.compile(r"snow|flurr|sleet|wintry", re.I), 1, 1),
    (re.compile(r"light rain|drizzle|sprinkle|mist|showers? possible|chance of rain", re.I), 1, 0),
    (re.compile(r"rain|shower|wet", re.I), 2, 0),
]


def parse_weather_text(text) -> dict:
    """Interpreta la descripcion de nflverse. Devuelve rain_level y snow."""
    if not isinstance(text, str) or not text.strip():
        return {"rain_level_txt": np.nan, "snow_txt": np.nan}
    desc = text.split("Temp")[0]  # la parte descriptiva va antes de "Temp:"
    for pattern, level, snow in _TEXT_RULES:
        if pattern.search(desc):
            return {"rain_level_txt": level, "snow_txt": snow}
    return {"rain_level_txt": 0, "snow_txt": 0}


_WIND = re.compile(r"Wind:[^0-9]*?(\d{1,2})", re.I)
_CALM = re.compile(r"Wind:\s*calm", re.I)
_TEMP = re.compile(r"Temp:\s*(-?\d+)", re.I)


def parse_temp_wind(text) -> dict:
    """Temperatura y viento desde el mismo texto ("Temp: 41 F, ... Wind: NW 18 mph").

    games.csv deja vacias las columnas temp/wind en muchos partidos recientes (72% de
    los de 2026 al aire libre, 46% de 2022). Sin esto se rellenaban con 60 F y 6 mph:
    un partido con viento de 20 mph se entrenaba como si fuera un dia tranquilo.
    """
    out = {"wind_txt": np.nan, "temp_txt": np.nan}
    if not isinstance(text, str):
        return out
    if m := _WIND.search(text):
        out["wind_txt"] = float(m.group(1))
    elif _CALM.search(text):
        out["wind_txt"] = 0.0
    if m := _TEMP.search(text):
        out["temp_txt"] = float(m.group(1))
    return out


# ----------------------------------------------------------------------- historico
def meteostat_game_weather(games_hist: pd.DataFrame, hourly: pd.DataFrame) -> pd.DataFrame:
    """Agrega el clima horario de Meteostat a la ventana de cada partido.

    games_hist: games.csv de WeatherData (game_id, TimeStartGame, TimeEndGame)
    hourly:     games_weather.csv (una fila por hora y partido)
    """
    h = hourly.copy()
    h["t"] = pd.to_datetime(h.TimeMeasure, format="%m/%d/%Y %H:%M")
    g = games_hist[["game_id", "TimeStartGame", "TimeEndGame"]].copy()
    g["start"] = pd.to_datetime(g.TimeStartGame, format="%m/%d/%Y %H:%M")
    g["end"] = pd.to_datetime(g.TimeEndGame, format="%m/%d/%Y %H:%M")
    h = h.merge(g[["game_id", "start", "end"]], on="game_id")
    # solo horas que caen dentro del partido (con 1 h de margen antes: campo ya mojado)
    h = h[(h.t >= h.start - pd.Timedelta(hours=1)) & (h.t <= h.end)]
    cond = h.EstimatedCondition.fillna("Clear")
    h["is_snow"] = cond.str.contains("Snow")
    agg = h.groupby("game_id").agg(
        precip_in=("Precipitation", "mean"),
        precip_max=("Precipitation", "max"),
        wind_obs=("WindSpeed", "mean"),
        temp_obs=("Temperature", "mean"),
        snow_hours=("is_snow", "sum"),
        wet_hours=("Precipitation", lambda s: int((s > 0.004).sum())),
    ).reset_index()
    agg["rain_level_num"] = [max(rain_level_from_rate(m), rain_level_from_rate(x) - 1)
                             for m, x in zip(agg.precip_in, agg.precip_max)]
    agg["snow_num"] = (agg.snow_hours > 0).astype(int)
    return agg.rename(columns={"game_id": "old_game_id"})


def build_game_weather(games: pd.DataFrame, pbp_weather: pd.DataFrame,
                       meteostat: pd.DataFrame | None) -> pd.DataFrame:
    """Une todas las fuentes en las variables canonicas por game_id.

    games: games.csv de nflverse (roof, temp, wind, old_game_id)
    pbp_weather: game_id + weather (texto) extraido del play-by-play
    meteostat: salida de meteostat_game_weather (o None)
    """
    g = games[["game_id", "old_game_id", "roof", "temp", "wind"]].copy()
    g = g.merge(pbp_weather, on="game_id", how="left")
    txt = pd.DataFrame([{**parse_weather_text(t), **parse_temp_wind(t)} for t in g.weather])
    g = pd.concat([g.reset_index(drop=True), txt], axis=1)
    if meteostat is not None and len(meteostat):
        g["old_game_id"] = pd.to_numeric(g.old_game_id, errors="coerce")
        g = g.merge(meteostat, on="old_game_id", how="left")
    else:
        for c in ["precip_in", "rain_level_num", "snow_num", "wind_obs", "temp_obs"]:
            g[c] = np.nan

    g["indoor"] = g.roof.isin(INDOOR_ROOFS).astype(int)
    # Prioridad: numerico (Meteostat) > texto de nflverse > 0
    g["weather_source"] = np.where(g.rain_level_num.notna(), "meteostat",
                                   np.where(g.rain_level_txt.notna(), "nflverse_text", "none"))
    rain = g.rain_level_num.fillna(g.rain_level_txt).fillna(0)
    snow = g.snow_num.fillna(g.snow_txt).fillna(0)
    # Si el texto dice lluvia pero el numerico dice 0, tomamos el maximo: la estacion
    # meteorologica puede estar a varios km y el texto lo escribio alguien en el estadio.
    rain = np.maximum(rain, g.rain_level_txt.fillna(0))
    snow = np.maximum(snow, g.snow_txt.fillna(0))
    g["temp_f"] = g.temp.fillna(g.temp_txt).fillna(g.temp_obs).fillna(60.0)
    g["wind_mph"] = g.wind.fillna(g.wind_txt).fillna(g.wind_obs).fillna(6.0)
    g["precip_in"] = g.precip_in.fillna(rain.map({0: 0.0, 1: 0.04, 2: 0.15, 3: 0.40}))
    g["rain_level"] = rain.astype(float)
    g["snow"] = snow.astype(float)
    # Domo/techo cerrado: condiciones neutras de laboratorio
    ind = g.indoor == 1
    g.loc[ind, ["wind_mph", "precip_in", "rain_level", "snow"]] = 0.0
    g.loc[ind, "temp_f"] = 70.0
    g["wet"] = ((g.rain_level >= 1) | (g.snow >= 1)).astype(float)
    g["weather_text"] = g.weather
    return g[["game_id", "indoor", "temp_f", "wind_mph", "precip_in", "rain_level", "snow", "wet",
              "weather_source", "weather_text"]]


# ---------------------------------------------------------------------- pronostico
OPEN_METEO = "https://api.open-meteo.com/v1/forecast"
HOURLY_VARS = ["temperature_2m", "precipitation", "precipitation_probability", "snowfall",
               "wind_speed_10m", "wind_gusts_10m", "wind_direction_10m", "weather_code"]


def fetch_open_meteo(lat: float, lon: float, timeout: int = 30) -> dict:
    """Pronostico horario de 16 dias. Sin API key. Unidades imperiales."""
    params = {
        "latitude": lat, "longitude": lon, "hourly": ",".join(HOURLY_VARS),
        "temperature_unit": "fahrenheit", "wind_speed_unit": "mph",
        "precipitation_unit": "inch", "timezone": "UTC", "forecast_days": 16,
    }
    with urlopen(f"{OPEN_METEO}?{urlencode(params)}", timeout=timeout) as r:
        return json.load(r)


def summarize_forecast(payload: dict, kickoff_utc: datetime, roof: str) -> dict:
    """Convierte el JSON horario en las variables canonicas del modelo.

    Toma las horas [kickoff, kickoff+3h]. La lluvia esperada se calcula como
    E[nivel] = P(precip) * nivel_si_llueve, donde nivel_si_llueve sale de la
    intensidad pronosticada condicionada a que llueva (precip / P).
    """
    if roof in INDOOR_ROOFS:
        return {"indoor": 1, "temp_f": 70.0, "wind_mph": 0.0, "gust_mph": 0.0, "precip_in": 0.0,
                "rain_level": 0.0, "snow": 0.0, "wet": 0.0, "precip_prob": 0.0, "source": "indoor"}
    h = pd.DataFrame(payload["hourly"])
    h["time"] = pd.to_datetime(h.time)
    k = pd.Timestamp(kickoff_utc).tz_localize(None) if pd.Timestamp(kickoff_utc).tzinfo else pd.Timestamp(kickoff_utc)
    w = h[(h.time >= k.floor("h")) & (h.time <= k.floor("h") + pd.Timedelta(hours=GAME_HOURS))]
    if w.empty:
        raise ValueError("El partido esta fuera del horizonte de pronostico (16 dias).")
    p = (w.precipitation_probability.fillna(0) / 100.0).clip(0, 1)
    # P(llueve durante el partido). Las probabilidades horarias estan muy
    # correlacionadas (es el mismo frente de lluvia), asi que NO las tratamos como
    # independientes (1-prod(1-p) inflaria 4 horas de 30% a 76%). Usamos el maximo.
    p_any = float(p.max())
    rate = float(w.precipitation.fillna(0).mean())
    # Intensidad si llueve: la cantidad pronosticada es un valor esperado, la
    # "deshacemos" dividiendo por la probabilidad (acotado para no explotar).
    rate_if = rate / max(p.mean(), 0.15) if rate > 0 else LIGHT / 2
    level_if = max(rain_level_from_rate(rate_if), 1)
    snow_frac = float((w.snowfall.fillna(0) > 0).mean())
    return {
        "indoor": 0,
        "temp_f": float(w.temperature_2m.mean()),
        "wind_mph": float(w.wind_speed_10m.mean()),
        "gust_mph": float(w.wind_gusts_10m.max()),
        "precip_in": rate,
        "precip_prob": p_any,
        "rain_level": p_any * level_if * (1 - snow_frac),
        "snow": p_any * snow_frac,
        "wet": p_any,
        "source": "open-meteo",
    }


def forecast_for_games(games: pd.DataFrame, stadiums: pd.DataFrame, fetch=fetch_open_meteo) -> pd.DataFrame:
    """Pronostico para cada partido pendiente. `fetch` se puede sustituir en tests."""
    from .schedule import kickoff_utc  # import local para evitar ciclos

    st = stadiums.set_index("stadium_id")
    cache, rows = {}, []
    for g in games.itertuples():
        base = {"game_id": g.game_id}
        if g.stadium_id not in st.index:
            rows.append({**base, "source": "sin_coordenadas"}); continue
        s = st.loc[g.stadium_id]
        key = (round(s.lat, 2), round(s.lon, 2))
        try:
            if key not in cache:
                cache[key] = fetch(s.lat, s.lon)
            rows.append({**base, **summarize_forecast(cache[key], kickoff_utc(g.gameday, g.gametime), g.roof)})
        except Exception as e:  # red caida, fuera de horizonte, etc.
            rows.append({**base, "source": f"error: {e}"})
    return pd.DataFrame(rows)

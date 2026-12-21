"""Pruebas de las piezas matematicas y del clima (sin red)."""
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from nflapp.odds import american_to_decimal, decimal_to_american, no_vig, ev, kelly
from nflapp.data.weather import parse_temp_wind, parse_weather_text, summarize_forecast, rain_level_from_rate
from nflapp.models.distributions import KeyNumberDist
from nflapp.models.qb import add_qb_delta
from nflapp.models.weather_effects import weather_matrix


def test_odds_conversions():
    assert american_to_decimal(150) == pytest.approx(2.5)
    assert american_to_decimal(-120) == pytest.approx(1 + 100 / 120)
    assert decimal_to_american(2.5) == 150
    assert decimal_to_american(1.5) == -200


def test_no_vig_sums_to_one_and_power_penalizes_longshot():
    a, b = no_vig(1.25, 4.2)
    assert a + b == pytest.approx(1)
    m_a, _ = no_vig(1.25, 4.2, "multiplicative")
    assert a > m_a  # el metodo potencia carga mas vig al longshot -> favorito mas probable


def test_ev_and_kelly():
    assert ev(0.5, 2.0) == pytest.approx(0)
    assert ev(0.55, 1.909) > 0
    assert kelly(0.5, 1.909) == 0
    assert 0 < kelly(0.6, 2.0) <= 0.03


def test_weather_text():
    assert parse_weather_text("Light Rain Temp: 45° F")["rain_level_txt"] == 1
    assert parse_weather_text("Rain Temp: 45° F")["rain_level_txt"] == 2
    assert parse_weather_text("Snow Temp: 21° F")["snow_txt"] == 1
    assert parse_weather_text("Sunny Temp: 70° F")["rain_level_txt"] == 0
    # 'Rain' despues de 'Temp' (p.ej. en humedad) no debe contar
    assert parse_weather_text("Cloudy Temp: 50° F, Rain chance 0%")["rain_level_txt"] == 0


def test_rain_levels():
    assert rain_level_from_rate(0) == 0
    assert rain_level_from_rate(0.05) == 1
    assert rain_level_from_rate(0.2) == 2
    assert rain_level_from_rate(0.5) == 3


def _payload(prob, precip, wind=8.0):
    t = pd.date_range("2026-12-13 15:00", periods=8, freq="h")
    n = len(t)
    return {"hourly": {"time": [x.strftime("%Y-%m-%dT%H:%M") for x in t], "temperature_2m": [38.0] * n,
                       "precipitation": [precip] * n, "precipitation_probability": [prob] * n,
                       "snowfall": [0.0] * n, "wind_speed_10m": [wind] * n, "wind_gusts_10m": [wind * 1.5] * n,
                       "wind_direction_10m": [270] * n, "weather_code": [61] * n}}


def test_forecast_probability_weighting():
    k = datetime(2026, 12, 13, 18, 0)
    dry = summarize_forecast(_payload(0, 0.0), k, "outdoors")
    wet = summarize_forecast(_payload(90, 0.12), k, "outdoors")
    maybe = summarize_forecast(_payload(30, 0.02), k, "outdoors")
    assert dry["wet"] == 0 and dry["rain_level"] == 0
    assert wet["wet"] == pytest.approx(0.9) and wet["rain_level"] >= 1.8
    assert 0 < maybe["wet"] < wet["wet"]
    assert summarize_forecast(_payload(90, 0.3), k, "dome")["wet"] == 0


def test_weather_matrix_zero_indoors():
    df = pd.DataFrame({"indoor": [1, 0], "wet": [1, 1], "rain_level": [3, 3], "wind_mph": [30, 25],
                       "snow": [0, 0], "temp_f": [10, 30]})
    X = weather_matrix(df)
    assert (X[0] == 0).all()
    assert X[1].tolist() == [1, 1, 15, 0, 10]


def test_key_numbers_fair_line_is_5050():
    rng = np.random.default_rng(0)
    mu = rng.normal(0, 6, 4000)
    actual = np.round(mu + rng.normal(0, 13, 4000)).astype(int)
    actual[rng.random(4000) < 0.1] = 3  # numero clave artificial
    d = KeyNumberDist.fit(mu, actual, 13, -60, 60)
    w, p, l = d.p_cover(-4.5, -4.5)
    assert w == pytest.approx(l, abs=1e-3)
    # comprar el 3: -2.5 vale mas que -3.5 cuando la masa en 3 es grande
    assert d.p_cover(3, 2.5)[0] - d.p_cover(3, 3.5)[0] > 0.1


def test_temp_and_wind_from_text():
    assert parse_temp_wind("Cloudy Temp: -3° F, Humidity: 80%, Wind: NW 18 mph") == {"wind_txt": 18, "temp_txt": -3}
    assert parse_temp_wind("Sunny Temp: 70° F, Wind: Calm")["wind_txt"] == 0
    assert np.isnan(parse_temp_wind("Temp: ° F, Wind: mph")["wind_txt"])
    assert np.isnan(parse_temp_wind(None)["temp_txt"])


def test_implied_line_from_uneven_odds():
    rng = np.random.default_rng(0)
    mu = rng.normal(0, 6, 4000)
    d = KeyNumberDist.fit(mu, np.round(mu + rng.normal(0, 13, 4000)).astype(int), 13, -60, 60)
    assert d.implied_mu(3, 0.5) == pytest.approx(3, abs=0.01)
    assert d.implied_mu(3, 0.54) > 3.3
    # ajustes menores a medio punto tambien mueven la probabilidad, y en orden
    p = [d.p_over(m, 3.5)[0] for m in (3.1, 3.3, 3.5, 3.7)]
    assert p == sorted(p) and p[0] < p[1]


def test_qb_delta_only_when_starter_changes():
    days = pd.date_range("2025-09-07", periods=10, freq="7D")
    g = pd.DataFrame({"game_id": [f"g{i}" for i in range(10)], "kickoff_utc": days, "home_team": "A", "away_team": "B",
                      "home_qb_id": ["bueno"] * 9 + ["novato"], "away_qb_id": ["x"] * 9 + [None]})
    q = pd.DataFrame({"player_id": ["bueno"] * 9 + ["x"] * 9, "kickoff_utc": list(days[:9]) * 2,
                      "qb_epa": [10.0] * 9 + [0.0] * 9, "qb_plays": 40.0})
    out = add_qb_delta(g, q)
    assert out.home_qb_delta.iloc[8] == pytest.approx(0)
    assert out.home_qb_delta.iloc[9] < -3      # sale el bueno, entra uno sin historial
    assert out.away_qb_delta.iloc[9] == pytest.approx(0)  # sin anuncio: se supone el mismo

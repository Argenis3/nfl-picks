"""Matematica de apuestas + cliente de The Odds API (lineas y props en vivo).

Conversiones
  americana -> decimal:  +150 -> 2.50 ; -120 -> 1 + 100/120 = 1.833
  prob. implicita = 1/decimal (incluye el margen de la casa, "vig").

Quitar el vig (dos lados A y B con prob. implicitas pA + pB = 1 + overround):
  * multiplicativo: pA / (pA + pB). Simple, estandar.
  * potencia: buscar k tal que pA^k + pB^k = 1. Reparte mas vig sobre el lado
    caro (longshot), que es lo que hacen las casas en la practica. Lo usamos
    por defecto en moneylines desbalanceados.

Valor esperado por unidad apostada:  EV = p_win*(dec-1) - p_loss   (push = 0)
Kelly: f* = (b*p - q)/b con b = dec-1. Recomendamos 1/4 de Kelly: el Kelly
completo asume que tu p es exacta; con error de estimacion sobreapuesta y la
varianza es brutal. Ademas se topa en 3% del bankroll.
"""
import json
import os
import re
import unicodedata
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
from scipy.optimize import brentq


def american_to_decimal(a: float) -> float:
    a = float(a)
    return 1 + (a / 100 if a > 0 else 100 / abs(a))


def decimal_to_american(d: float) -> int:
    return int(round((d - 1) * 100)) if d >= 2 else int(round(-100 / (d - 1)))


def no_vig(dec_a: float, dec_b: float, method: str = "power") -> tuple[float, float]:
    pa, pb = 1 / dec_a, 1 / dec_b
    if method == "multiplicative" or abs(pa + pb - 1) < 1e-9:
        return pa / (pa + pb), pb / (pa + pb)
    k = brentq(lambda k: pa ** k + pb ** k - 1, 0.5, 3.0)
    return pa ** k, pb ** k


def ev(p_win: float, dec: float, p_push: float = 0.0) -> float:
    return p_win * (dec - 1) - (1 - p_win - p_push)


def kelly(p_win: float, dec: float, p_push: float = 0.0, fraction: float = 0.25, cap: float = 0.03) -> float:
    b = dec - 1
    p = p_win / (1 - p_push) if p_push < 1 else 0  # condicionado a que no haya push
    f = (b * p - (1 - p)) / b
    return float(np.clip(f * fraction, 0, cap))


def fair_decimal(p_win: float, p_push: float = 0.0) -> float:
    return (1 - p_push) / p_win if p_win > 0 else np.inf


# ----------------------------------------------------------------- The Odds API
BASE = "https://api.the-odds-api.com/v4/sports/americanfootball_nfl"
TEAMS = dict(zip(
    ['Arizona Cardinals', 'Atlanta Falcons', 'Baltimore Ravens', 'Buffalo Bills', 'Carolina Panthers',
     'Chicago Bears', 'Cincinnati Bengals', 'Cleveland Browns', 'Dallas Cowboys', 'Denver Broncos',
     'Detroit Lions', 'Green Bay Packers', 'Houston Texans', 'Indianapolis Colts', 'Jacksonville Jaguars',
     'Kansas City Chiefs', 'Las Vegas Raiders', 'Los Angeles Chargers', 'Los Angeles Rams', 'Miami Dolphins',
     'Minnesota Vikings', 'New England Patriots', 'New Orleans Saints', 'New York Giants', 'New York Jets',
     'Philadelphia Eagles', 'Pittsburgh Steelers', 'San Francisco 49ers', 'Seattle Seahawks',
     'Tampa Bay Buccaneers', 'Tennessee Titans', 'Washington Commanders'],
    ['ARI', 'ATL', 'BAL', 'BUF', 'CAR', 'CHI', 'CIN', 'CLE', 'DAL', 'DEN', 'DET', 'GB', 'HOU', 'IND', 'JAX',
     'KC', 'LV', 'LAC', 'LA', 'MIA', 'MIN', 'NE', 'NO', 'NYG', 'NYJ', 'PHI', 'PIT', 'SF', 'SEA', 'TB', 'TEN',
     'WAS']))
PROP_MARKETS = {"player_pass_yds": "passing_yards", "player_pass_completions": "completions",
                "player_pass_tds": "passing_tds", "player_rush_yds": "rushing_yards",
                "player_reception_yds": "receiving_yards", "player_receptions": "receptions",
                "player_rush_reception_yds": "rush_rec_yards", "player_anytime_td": "anytime_td"}


def name_key(name: str) -> str:
    """Normalizacion exacta (de tu V4): sin acentos, sin sufijos Jr/III. Nunca fuzzy."""
    name = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    name = re.sub(r"[^a-z0-9 ]", "", name)
    return " ".join(w for w in name.split() if w not in {"jr", "sr", "ii", "iii", "iv"})


class OddsClient:
    def __init__(self, key: str | None = None):
        self.key = key or os.environ.get("ODDS_API_KEY")
        if not self.key:
            raise ValueError("Falta la clave de The Odds API (variable ODDS_API_KEY).")
        self.remaining = None

    def _get(self, path, params):
        params = {**params, "apiKey": self.key}
        try:
            with urlopen(Request(f"{BASE}{path}?{urlencode(params)}"), timeout=40) as r:
                self.remaining = r.headers.get("x-requests-remaining")
                return json.load(r)
        except HTTPError as e:
            raise ValueError(f"The Odds API respondio HTTP {e.code} (clave, plan o cupo).") from None
        except (URLError, TimeoutError):
            raise ValueError("No se pudo conectar a The Odds API.") from None

    def game_lines(self, regions="us", bookmakers=None):
        """h2h, spreads y totals de todos los partidos proximos (1 credito por mercado/region)."""
        p = {"regions": regions, "markets": "h2h,spreads,totals", "oddsFormat": "decimal"}
        if bookmakers:
            p = {**p, "bookmakers": bookmakers}
            p.pop("regions")
        return self._get("/odds", p)

    def events(self):
        return self._get("/events", {})

    def event_props(self, event_id, markets=tuple(PROP_MARKETS), regions="us"):
        return self._get(f"/events/{event_id}/odds",
                         {"regions": regions, "markets": ",".join(markets), "oddsFormat": "decimal"})


def flatten_game_lines(payload) -> list[dict]:
    """Una fila por (partido, casa, mercado, lado)."""
    rows = []
    for ev_ in payload:
        home, away = TEAMS.get(ev_["home_team"]), TEAMS.get(ev_["away_team"])
        for b in ev_.get("bookmakers", []):
            for m in b.get("markets", []):
                for o in m.get("outcomes", []):
                    side = TEAMS.get(o["name"], o["name"].lower())
                    rows.append({"event_id": ev_["id"], "commence_time": ev_["commence_time"], "home_team": home,
                                 "away_team": away, "book": b["key"], "market": m["key"], "side": side,
                                 "point": o.get("point"), "decimal": o["price"]})
    return rows


def flatten_props(payload) -> list[dict]:
    rows = []
    for b in payload.get("bookmakers", []):
        for m in b.get("markets", []):
            mk = PROP_MARKETS.get(m["key"])
            if not mk:
                continue
            for o in m.get("outcomes", []):
                rows.append({"event_id": payload["id"], "book": b["key"], "market": mk,
                             "player": o.get("description", ""), "name_key": name_key(o.get("description", "")),
                             "side": str(o.get("name", "")).lower(),
                             "line": o.get("point", 0.5), "decimal": o["price"]})
    return rows

"""Modelo de partido: puntos esperados de cada equipo -> spread, total y moneyline.

Es la evolucion del ridge de margen de tu modelo V1-V4. Cambios y por que:

1. De UN rating por equipo a DOS (ataque O y defensa D).
   Tu ridge solo predecia el margen, asi que no podia decir nada del total.
   Con ataque/defensa predecimos los puntos de cada lado:
       pts_local  = mu + h + O[local]  + D[visita] + clima
       pts_visita = mu     + O[visita] + D[local]  + clima
   margen = pts_local - pts_visita ; total = pts_local + pts_visita.
   Se conserva lo bueno de V1: ridge (alpha) que encoge hacia 0 a los equipos
   con poca muestra y pesos con vida media (half_life) para que lo reciente pese mas.

2. Objetivo "denoised": en vez de los puntos crudos usamos una mezcla
       y = (1-w_epa)*puntos + w_epa*(a + b*EPA_ofensivo)
   El EPA mide lo que la ofensiva genero jugada a jugada; elimina parte de la
   suerte (fumbles recuperados, FG fallados, TD de regreso). a y b se estiman
   por MCO sobre la historia (aprox. 22.4 + 0.73*EPA).

3. Clima como "offset": restamos el efecto del clima (weather_effects.py) al
   objetivo ANTES de estimar ratings. Asi Green Bay no queda con peor ataque
   por jugar en diciembre con nieve, y al predecir sumamos el clima del partido.

4. QB titular (qb.py): si hoy no juega el QB que produjo el rating, se suma la
   diferencia de valor entre los dos.

5. Distribucion discreta con numeros clave (ver distributions.py) en lugar de
   una normal continua: el 3 y el 7 concentran ~25% de los margenes y eso
   cambia mucho el valor de -2.5 vs -3.5.
"""
from dataclasses import dataclass, field, asdict

import numpy as np
import pandas as pd

from .weather_effects import fit_weather_effects, WeatherEffects

QB_WEIGHT = 0.9  # puntos del equipo por punto de qb_delta (ver qb.py; estimado en 2016-2020)
EPA_A, EPA_B = 22.4, 0.734  # se recalculan en fit(); valores por defecto informativos


@dataclass
class GameConfig:
    alpha: float = 4.0         # ridge sobre ratings (mas alto = mas encogimiento a la media)
    half_life: float = 0.4     # anios; peso = 0.5 ** (edad / half_life). Elegido en 2016-2020
    years: int = 3             # ventana de entrenamiento de ratings
    w_epa: float = 0.5         # peso del componente EPA en el objetivo
    use_weather: bool = True
    use_qb: bool = True        # corrige el rating cuando cambia el QB titular (qb.py)
    season_regress: float = 0.0  # reservado: regresion extra entre temporadas


class GameModel:
    def __init__(self, config: GameConfig | None = None):
        self.config = config or GameConfig()
        self.wx: WeatherEffects | None = None

    # ------------------------------------------------------------------ fit
    def fit(self, team_games: pd.DataFrame, cutoff, weather: WeatherEffects | None = None):
        c = self.config
        self.cutoff = pd.Timestamp(cutoff)
        d = team_games[(team_games.kickoff_utc < self.cutoff) & team_games.played &
                       (team_games.kickoff_utc >= self.cutoff - pd.DateOffset(years=c.years))].copy()
        if len(d) < 400:
            raise ValueError("Muy pocos partidos antes del corte.")
        # calibracion EPA -> puntos con toda la ventana
        ok = d.epa.notna()
        self.epa_a, self.epa_b = np.polyfit(d.loc[ok, "epa"], d.loc[ok, "points"], 1)[::-1]
        epa_pts = np.where(ok, self.epa_a + self.epa_b * d.epa.fillna(0), d.points)
        y = (1 - c.w_epa) * d.points.to_numpy(float) + c.w_epa * epa_pts

        if c.use_weather:
            self.wx = weather or fit_weather_effects(team_games, self.cutoff)
            y = y - self.wx.points_per_team(d)

        self.teams = sorted(set(d.team) | set(d.opp))
        ix = {t: i for i, t in enumerate(self.teams)}
        n, T = len(d), len(self.teams)
        X = np.zeros((n, 2 + 2 * T))
        X[:, 0] = 1.0
        X[:, 1] = ((d.is_home == 1) & (d.neutral_site == 0)).to_numpy(float)
        X[np.arange(n), 2 + d.team.map(ix).to_numpy()] = 1.0          # ataque propio
        X[np.arange(n), 2 + T + d.opp.map(ix).to_numpy()] = 1.0       # defensa rival
        age = (self.cutoff - d.kickoff_utc).dt.days.to_numpy() / 365.25
        w = 0.5 ** (age / c.half_life)
        pen = np.r_[0.0, 0.0, np.full(2 * T, c.alpha)]
        A = X.T @ (w[:, None] * X) + np.diag(pen)
        self.beta = np.linalg.solve(A, X.T @ (w * y))
        self.mu, self.hfa = self.beta[0], self.beta[1]
        self.off = dict(zip(self.teams, self.beta[2:2 + T]))
        self.dfn = dict(zip(self.teams, self.beta[2 + T:]))
        self.n_train = n
        return self

    # -------------------------------------------------------------- predict
    def predict(self, games: pd.DataFrame, weather: pd.DataFrame | None = None) -> pd.DataFrame:
        """games: filas de games.parquet. weather: variables canonicas por game_id
        (pronostico). Si no se da, usa las columnas de clima de `games` (observado)."""
        g = games.copy()
        if weather is not None:
            cols = ["indoor", "temp_f", "wind_mph", "precip_in", "rain_level", "snow", "wet"]
            g = g.drop(columns=[c for c in cols if c in g]).merge(
                weather[["game_id"] + [c for c in cols if c in weather]], on="game_id", how="left")
        home_adv = np.where(g.location.eq("Neutral"), 0.0, self.hfa)
        o = lambda t: np.array([self.off.get(x, 0.0) for x in t])
        dd = lambda t: np.array([self.dfn.get(x, 0.0) for x in t])
        wx = self.wx.points_per_team(g) if (self.wx is not None) else np.zeros(len(g))
        g["pts_home"] = self.mu + home_adv + o(g.home_team) + dd(g.away_team) + wx
        g["pts_away"] = self.mu + o(g.away_team) + dd(g.home_team) + wx
        # cambio de QB: el rating del equipo trae adentro al QB que venia jugando
        if self.config.use_qb and "home_qb_delta" in g:
            g["pts_home"] += QB_WEIGHT * g.home_qb_delta.fillna(0)
            g["pts_away"] += QB_WEIGHT * g.away_qb_delta.fillna(0)
        g["model_margin"] = g.pts_home - g.pts_away
        g["model_total"] = g.pts_home + g.pts_away
        g["weather_pts_total"] = 2 * wx
        return g

    def ratings(self) -> pd.DataFrame:
        r = pd.DataFrame({"team": self.teams, "ataque": [self.off[t] for t in self.teams],
                          "defensa_permite": [self.dfn[t] for t in self.teams]})
        r["neto"] = r.ataque - r.defensa_permite
        return r.sort_values("neto", ascending=False).reset_index(drop=True)

    def info(self) -> dict:
        return {"config": asdict(self.config), "mu": float(self.mu), "hfa": float(self.hfa),
                "epa_to_points": [float(self.epa_a), float(self.epa_b)], "n_train": self.n_train,
                "weather": None if self.wx is None else self.wx.table().to_dict("records")}

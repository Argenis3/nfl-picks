"""Efecto del clima sobre los puntos de un equipo.

Matematica
----------
Para cada fila equipo-partido (perspectiva ofensiva):

    puntos = mu + h*local + O[equipo,temporada] + D[rival,temporada] + w . x_clima + error

O y D son efectos fijos de ataque y defensa *por temporada*, penalizados con
ridge (lambda). Estan ahi para controlar la calidad: sin ellos, el modelo
confundiria "Buffalo juega en la nieve" con "la nieve sube los puntos" si
Buffalo es bueno. Los coeficientes de clima w NO se penalizan y se estiman con
toda la historia anterior al corte SIN decaimiento temporal: el efecto fisico
de la lluvia no cambia de un ano a otro, y necesitamos la muestra completa
porque los partidos con lluvia son pocos (~10%).

Variables de clima (todas 0 en domo):
    wet    0..1  balon mojado (lluvia o nieve; en pronostico = probabilidad)
    heavy  0..1  lluvia moderada/fuerte (rain_level-1 acotado a [0,1])
    wind   mph por encima de 10  (por debajo el efecto es despreciable)
    snow   0..1
    cold   grados F por debajo de 40

Por que umbral en el viento: la relacion no es lineal. Los pases largos y los
goles de campo empiezan a sufrir de ~10-12 mph en adelante; una recta desde 0
diluye el efecto. max(viento-10, 0) es una "bisagra" (hinge) con 1 parametro.

El resultado se reporta POR EQUIPO; el efecto en el total es el doble.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

WX_FEATURES = ["wet", "heavy", "wind", "snow", "cold"]


def weather_matrix(df: pd.DataFrame) -> np.ndarray:
    """De variables canonicas a la matriz de features de clima."""
    indoor = df["indoor"].fillna(0).to_numpy() == 1
    X = np.column_stack([
        df["wet"].fillna(0).clip(0, 1),
        (df["rain_level"].fillna(0) - 1).clip(0, 1),
        (df["wind_mph"].fillna(0) - 10).clip(lower=0),
        df["snow"].fillna(0).clip(0, 1),
        (40 - df["temp_f"].fillna(60)).clip(lower=0),
    ]).astype(float)
    X[indoor] = 0.0
    return X


@dataclass
class WeatherEffects:
    coef: np.ndarray           # por equipo, en puntos
    se: np.ndarray             # error estandar aproximado
    n_games: int
    n_wet: int

    def points_per_team(self, df: pd.DataFrame) -> np.ndarray:
        return weather_matrix(df) @ self.coef

    def table(self) -> pd.DataFrame:
        return pd.DataFrame({"feature": WX_FEATURES, "pts_por_equipo": self.coef, "se": self.se,
                             "pts_total": 2 * self.coef})


def fit_weather_effects(team_games: pd.DataFrame, cutoff, years: int = 12, lam: float = 4.0,
                        shrink_to_zero: float = 30.0) -> WeatherEffects:
    """Estima w con efectos fijos equipo-temporada penalizados.

    shrink_to_zero: penalizacion pequena hacia 0 sobre los coeficientes de clima
    (equivale a un prior N(0, s^2)). Con pocos partidos de nieve evita que un solo
    partido loco de 2013 defina el coeficiente.
    """
    cutoff = pd.Timestamp(cutoff)
    d = team_games[(team_games.kickoff_utc < cutoff) & team_games.played &
                   (team_games.kickoff_utc >= cutoff - pd.DateOffset(years=years))].copy()
    d["ts_off"] = d.team + "_" + d.season.astype(str)
    d["ts_def"] = d.opp + "_" + d.season.astype(str)
    off = pd.get_dummies(d.ts_off, dtype=float)
    dfn = pd.get_dummies(d.ts_def, dtype=float)
    W = weather_matrix(d)
    home = ((d.is_home == 1) & (d.neutral_site == 0)).astype(float).to_numpy()[:, None]
    X = np.hstack([np.ones((len(d), 1)), home, W, off.to_numpy(), dfn.to_numpy()])
    y = d.points.to_numpy(float)
    k_fixed = 2 + W.shape[1]
    pen = np.r_[np.zeros(2), np.full(W.shape[1], 1.0 / shrink_to_zero), np.full(X.shape[1] - k_fixed, lam)]
    A = X.T @ X + np.diag(pen)
    beta = np.linalg.solve(A, X.T @ y)
    resid = y - X @ beta
    s2 = resid.var()
    cov = s2 * np.linalg.inv(A)  # aproximacion (ignora correlacion intra-partido)
    idx = slice(2, k_fixed)
    return WeatherEffects(coef=beta[idx], se=np.sqrt(np.diag(cov)[idx]),
                          n_games=len(d) // 2, n_wet=int((W[:, 0] > 0).sum() // 2))

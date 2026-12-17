"""Modelo anclado al mercado: linea justa = linea del mercado + ajustes.

Por que anclar al mercado
-------------------------
El backtest walk-forward (2016-2026) muestra lo que cualquier modelador serio
termina encontrando: unos ratings construidos con datos publicos NO superan a
la linea de cierre. MAE del margen: mercado ~9.7 vs modelo ~10.1. En una
regresion de (resultado - linea) sobre (modelo - linea), el coeficiente del
spread es ~0: el mercado ya incorporo todo lo que nuestros ratings saben.

Entonces la pregunta util no es "cual es el margen?" sino "en que se equivoca
el mercado de forma sistematica?". Para eso estimamos:

    resultado - linea = b0 + lam*(modelo - linea) + w . clima + error

con ridge (encoge b hacia 0) y walk-forward por temporada. Lo que sobrevive:
  * TOTALES: el mercado sub-reacciona al clima. Con viento > 10 mph el total
    real queda ~0.27 pts por mph por debajo de la linea; con lluvia ~2 pts
    mas y con lluvia moderada/fuerte otros ~2. (Clima observado; con
    pronostico el efecto esperado se reduce, por eso el pronostico entra
    ponderado por probabilidad.)
  * SPREAD: casi nada. lam ~ 0. El modelo de ratings sirve como chequeo de
    cordura y para cuando aun no hay linea, no como fuente de ventaja.

El intercepto b0 se fuerza a 0 por defecto: refleja tendencias de era (p.ej.
mas overs en 2020 sin publico) que no se pueden proyectar al futuro.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .weather_effects import weather_matrix, WX_FEATURES


@dataclass
class MarketAdjuster:
    lam: float
    w: np.ndarray            # coeficientes de clima sobre el residuo (en puntos del total/margen)
    ridge: float
    n: int

    @classmethod
    def fit(cls, model_line, market_line, actual, wx: np.ndarray, ridge: float = 50.0,
            use_weather: bool = True, use_model: bool = True):
        y = np.asarray(actual, float) - np.asarray(market_line, float)
        cols = []
        if use_model:
            cols.append(np.asarray(model_line, float) - np.asarray(market_line, float))
        if use_weather:
            cols.append(wx)
        X = np.column_stack(cols) if cols else np.zeros((len(y), 0))
        # ridge sin intercepto; escala de penalizacion relativa a n
        beta = np.linalg.solve(X.T @ X + ridge * np.eye(X.shape[1]), X.T @ y) if X.shape[1] else np.array([])
        lam = float(beta[0]) if use_model else 0.0
        w = beta[1:] if use_model else beta
        if not use_weather:
            w = np.zeros(len(WX_FEATURES))
        return cls(lam=max(lam, 0.0), w=np.asarray(w, float), ridge=ridge, n=len(y))

    def adjust(self, model_line, market_line, wx: np.ndarray) -> np.ndarray:
        market_line = np.asarray(market_line, float)
        return market_line + self.lam * (np.asarray(model_line, float) - market_line) + wx @ self.w

    def explain(self) -> dict:
        return {"lambda_modelo": self.lam, **{f"clima_{k}": float(v) for k, v in zip(WX_FEATURES, self.w)},
                "n": self.n}


def walk_forward_adjust(pred: pd.DataFrame, first_test: int, kind: str = "total",
                        min_train_seasons: int = 3, **kw) -> pd.DataFrame:
    """Para cada temporada S >= first_test, ajusta con temporadas < S y predice S."""
    p = pred.dropna(subset=["spread_line", "total_line"]).copy()
    model_col, line_col, act_col = (("model_total", "total_line", "game_total") if kind == "total"
                                    else ("model_margin", "spread_line", "home_margin"))
    wx = weather_matrix(p)
    out = []
    for s in sorted(p.season.unique()):
        if s < first_test:
            continue
        tr = (p.season < s).to_numpy() & p.played.to_numpy()
        if p.loc[tr, "season"].nunique() < min_train_seasons:
            continue
        adj = MarketAdjuster.fit(p.loc[tr, model_col], p.loc[tr, line_col], p.loc[tr, act_col], wx[tr], **kw)
        te = (p.season == s).to_numpy()
        q = p.loc[te].copy()
        q[f"fair_{kind}"] = adj.adjust(q[model_col], q[line_col], wx[te])
        q[f"lam_{kind}"] = adj.lam
        out.append(q)
    return pd.concat(out, ignore_index=True)

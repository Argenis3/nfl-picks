"""Modelo de player props: media proyectada + distribucion completa.

Estructura multiplicativa (modelo log-lineal):

    E[Y] = base * (pts_implicitos / pts_habituales)^e * (rival / liga)^d * exp(w . clima)

  base        Lo que el jugador produce "normalmente". EWMA de sus ultimos
              partidos (vida media de `hl` partidos) encogida hacia la media de su
              posicion con peso k (empirical Bayes):
                  base = (n_eff*ewma + k*media_pos) / (n_eff + k)
              Un WR con 3 partidos buenos no se proyecta como si fuera estrella.
  entorno     Puntos implicitos del equipo segun el mercado
              (total/2 + spread/2 si es local). Un equipo proyectado a 28 pts
              genera mas yardas que uno a 17. Se compara con los puntos que su
              equipo solia tener implicitos (para no contar doble la calidad).
  rival       Lo que esa defensa permite a la posicion (yardas de WR permitidas,
              etc.) en sus ultimos partidos, encogido hacia la liga.
  clima       Mismas variables que el modelo de partido. Aqui esta lo
              interesante: la lluvia y el viento NO afectan igual a todos los
              mercados. Pases y recepciones bajan; las carreras suben (mas
              intentos de carrera). El modelo estima un vector w por mercado.

e, d y w se estiman con un GLM Poisson (enlace log) usando log(base) como
offset. Para yardas no es "Poisson" literal: usamos la verosimilitud de
Poisson como estimador consistente de la media (quasi-Poisson); la dispersion
se modela despues.

Distribucion para calcular P(over):
  * Conteos (recepciones, pases completos, TD): Binomial negativa con
    dispersion r estimada por momentos: Var = mu + mu^2/r.
  * Yardas: distribucion empirica de la razon Y/mu, por tramos de mu.
    Las yardas tienen masa en 0, colas largas y pueden ser negativas
    (carreras); una gamma o normal se equivocan justo en las colas, que es
    donde estan las lineas alternativas.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from .weather_effects import weather_matrix, WX_FEATURES

POS_GROUP = {"QB": "QB", "RB": "RB", "FB": "RB", "WR": "WR", "TE": "TE", "K": "K"}

# mercado: (columna, posiciones elegibles, tipo de distribucion, columna de volumen para filtrar, minimo)
MARKETS = {
    "passing_yards":   ("passing_yards", ["QB"], "ratio", "attempts", 20),
    "completions":     ("completions", ["QB"], "negbin", "attempts", 20),
    "passing_tds":     ("passing_tds", ["QB"], "negbin", "attempts", 20),
    "rushing_yards":   ("rushing_yards", ["QB", "RB"], "ratio", "carries", 6),
    "receiving_yards": ("receiving_yards", ["WR", "TE", "RB"], "ratio", "targets", 3),
    "receptions":      ("receptions", ["WR", "TE", "RB"], "negbin", "targets", 3),
    "rush_rec_yards":  ("rush_rec_yards", ["RB", "WR"], "ratio", "touches", 6),
    "anytime_td":      ("td_count", ["QB", "RB", "WR", "TE"], "negbin", "touches", 3),
    # Pateadores: el viento y el frio les pegan directo (FG largos). Los puntos
    # dependen ademas de cuantos drives terminan en zona roca -> entorno (pts implicitos).
    "kicking_points":  ("kicking_points", ["K"], "ratio", "kick_att", 1.5),
    "fg_made":         ("fg_made", ["K"], "negbin", "kick_att", 1.5),
}


def add_features(pg: pd.DataFrame, hl: float = 4.0) -> pd.DataFrame:
    """Calcula para cada fila jugador-partido solo con informacion PREVIA."""
    d = pg[pg.position.isin(POS_GROUP)].copy()
    d["pos"] = d.position.map(POS_GROUP)
    d = d.sort_values(["player_id", "kickoff_utc"]).reset_index(drop=True)
    d["touches"] = d.carries.fillna(0) + d.receptions.fillna(0)
    for c in ["kicking_points", "kick_att", "fg_made"]:
        if c not in d:
            d[c] = np.nan
    d["td_count"] = d.td_count.fillna(0)
    d["implied_pts"] = np.where(d.is_home == 1, d.total_line / 2 + d.spread_line / 2,
                                d.total_line / 2 - d.spread_line / 2)
    stat_cols = sorted({m[0] for m in MARKETS.values()} | {"attempts", "carries", "targets", "touches", "kick_att"})
    g = d.groupby("player_id", sort=False)
    alpha = 1 - 0.5 ** (1 / hl)
    for c in stat_cols + ["implied_pts"]:
        d[f"ewm_{c}"] = g[c].transform(lambda s: s.astype(float).ewm(alpha=alpha, ignore_na=True).mean().shift(1))
    d["n_prev"] = g.cumcount()
    # n efectivo de la EWMA: sum(w)^2 / sum(w^2) aprox -> crece y satura en ~(2-a)/a
    a = alpha
    n = d.n_prev.to_numpy(float)
    d["n_eff"] = np.where(n > 0, (1 - (1 - a) ** n) ** 2 / (a ** 2) * (a * (2 - a)) / (1 - (1 - a) ** (2 * n) + 1e-12), 0)
    d["days_since"] = g.kickoff_utc.diff().dt.days
    d["prev_team"] = g.team.shift(1)
    return add_defense(d)


def add_defense(d: pd.DataFrame, window: int = 10) -> pd.DataFrame:
    """Stat permitida por cada defensa a cada grupo posicional, previa al partido."""
    cols = ["passing_yards", "completions", "passing_tds", "rushing_yards", "receiving_yards",
            "receptions", "rush_rec_yards", "td_count", "kicking_points", "fg_made"]
    allowed = d.groupby(["game_id", "kickoff_utc", "opponent_team", "pos"])[cols].sum().reset_index()
    allowed = allowed.sort_values("kickoff_utc")
    out = []
    for (team, pos), grp in allowed.groupby(["opponent_team", "pos"]):
        r = grp[cols].rolling(window, min_periods=1).sum().shift(1)
        cnt = grp[cols[0]].rolling(window, min_periods=1).count().shift(1)
        r = r.div(cnt, axis=0)
        r["n_def"] = cnt
        r[["game_id", "opponent_team", "pos"]] = grp[["game_id", "opponent_team", "pos"]]
        out.append(r)
    a = pd.concat(out)
    # media de liga por grupo posicional en la misma ventana aprox. (media expansiva por temporada)
    league = allowed.groupby("pos")[cols].transform(lambda s: s.expanding().mean().shift(1))
    league[["game_id", "opponent_team", "pos"]] = allowed[["game_id", "opponent_team", "pos"]]
    a = a.merge(league, on=["game_id", "opponent_team", "pos"], suffixes=("", "_lg"))
    k = 4.0  # encogimiento: 4 partidos "de liga" anadidos
    for c in cols:
        a[f"def_{c}"] = np.log(((a[c] * a.n_def + k * a[f"{c}_lg"]) / (a.n_def + k)) / a[f"{c}_lg"]).clip(-0.7, 0.7)
    return d.merge(a[["game_id", "opponent_team", "pos"] + [f"def_{c}" for c in cols]],
                   on=["game_id", "opponent_team", "pos"], how="left")


@dataclass
class MarketModel:
    market: str
    k_shrink: float
    coef: dict
    pos_mean: dict
    dist: str
    dispersion: float = np.nan          # binomial negativa
    ratio_bins: np.ndarray | None = None
    ratio_samples: list = field(default_factory=list)

    # ---------------------------------------------------------------- media
    def base(self, df: pd.DataFrame) -> np.ndarray:
        col = MARKETS[self.market][0]
        pm = df.pos.map(self.pos_mean).fillna(np.nanmean(list(self.pos_mean.values())))
        ew = df[f"ewm_{col}"].fillna(pm)
        return np.maximum((df.n_eff * ew + self.k_shrink * pm) / (df.n_eff + self.k_shrink), 0.05)

    def design(self, df: pd.DataFrame) -> np.ndarray:
        col = MARKETS[self.market][0]
        env = np.log((df.implied_pts / df.ewm_implied_pts).clip(0.5, 2)).fillna(0)
        dfn = df[f"def_{col}"].fillna(0)
        return np.column_stack([env, dfn, weather_matrix(df)])

    def mean(self, df: pd.DataFrame) -> np.ndarray:
        b = np.asarray(self.base(df), float)
        beta = np.array([self.coef["entorno"], self.coef["rival"]] + [self.coef[f"clima_{f}"] for f in WX_FEATURES])
        return b * np.exp(self.design(df) @ beta + self.coef["const"])

    # -------------------------------------------------------- probabilidades
    def p_over(self, mu: float, line: float) -> tuple[float, float]:
        """(P(Y > line), P(Y == line))."""
        if self.dist == "negbin":
            r = self.dispersion
            p = r / (r + mu)
            if np.isfinite(line) and float(line).is_integer():
                return float(stats.nbinom.sf(line, r, p)), float(stats.nbinom.pmf(line, r, p))
            return float(stats.nbinom.sf(np.floor(line), r, p)), 0.0
        b = int(np.clip(np.searchsorted(self.ratio_bins, mu) - 1, 0, len(self.ratio_samples) - 1))
        s = self.ratio_samples[b] * mu
        return float((s > line).mean()), float((s == line).mean())

    def quantiles(self, mu: float, qs=(0.1, 0.25, 0.5, 0.75, 0.9)) -> list:
        if self.dist == "negbin":
            r = self.dispersion
            return [float(stats.nbinom.ppf(q, r, r / (r + mu))) for q in qs]
        b = int(np.clip(np.searchsorted(self.ratio_bins, mu) - 1, 0, len(self.ratio_samples) - 1))
        return [float(np.quantile(self.ratio_samples[b] * mu, q)) for q in qs]


def eligible(df: pd.DataFrame, market: str) -> pd.Series:
    col, positions, _, vol, vmin = MARKETS[market]
    return (df.pos.isin(positions) & (df.n_prev >= 3) & (df[f"ewm_{vol}"] >= vmin) &
            (df.days_since.fillna(0) <= 60) & (df.prev_team == df.team) & df.total_line.notna())


def fit_market(train: pd.DataFrame, market: str, k_shrink: float = 2.0) -> MarketModel:
    import statsmodels.api as sm

    col, positions, dist, _, _ = MARKETS[market]
    t = train[eligible(train, market) & train[col].notna()].copy()
    pos_mean = t.groupby("pos")[col].mean().to_dict()
    m = MarketModel(market, k_shrink, {}, pos_mean, dist)
    b = np.asarray(m.base(t), float)
    X = sm.add_constant(m.design(t), has_constant="add")
    y = t[col].clip(lower=0).to_numpy(float)
    glm = sm.GLM(y, X, family=sm.families.Poisson(), offset=np.log(b)).fit()
    names = ["const", "entorno", "rival"] + [f"clima_{f}" for f in WX_FEATURES]
    m.coef = dict(zip(names, glm.params))
    m.coef_se = dict(zip(names, glm.bse))
    mu = m.mean(t)
    yy = t[col].to_numpy(float)
    if dist == "negbin":
        # momentos: Var(Y) = mu + mu^2/r  ->  r = sum(mu^2) / sum((y-mu)^2 - mu)
        excess = ((yy - mu) ** 2 - mu).sum()
        m.dispersion = float(np.clip((mu ** 2).sum() / max(excess, 1e-6), 0.5, 500))
    else:
        ratio = yy / mu
        m.ratio_bins = np.quantile(mu, np.linspace(0, 1, 6))
        m.ratio_bins[0], m.ratio_bins[-1] = -np.inf, np.inf
        idx = np.clip(np.searchsorted(m.ratio_bins, mu) - 1, 0, 4)
        m.ratio_samples = [np.sort(ratio[idx == i]) for i in range(5)]
    m.n_train = len(t)
    return m


def fit_all(features: pd.DataFrame, cutoff, seasons_back: int = 5) -> dict:
    cutoff = pd.Timestamp(cutoff)
    tr = features[(features.kickoff_utc < cutoff) &
                  (features.kickoff_utc >= cutoff - pd.DateOffset(years=seasons_back))]
    return {mk: fit_market(tr, mk) for mk in MARKETS}

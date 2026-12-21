"""Modelo de player props: media proyectada + distribucion completa.

Estructura multiplicativa (modelo log-lineal):

    E[Y] = base * exp(nivel + entorno + rival + bajas + clima)

  base        Lo que el jugador produce ultimamente: EWMA de sus partidos (vida
              media 4) encogida hacia la media de su posicion (empirical Bayes):
                  base = (n_eff*ewma + k*media_pos) / (n_eff + k)
  nivel       Correcciones a esa base que la EWMA de 4 partidos no ve:
              * largo plazo: la misma EWMA con vida media de 16 partidos. Dos
                juegos flojos no borran una temporada buena.
              * volumen: targets, acarreos, intentos y yardas aereas buscadas. El
                volumen es mucho mas estable que las yardas: quien recibio 9 pases
                buscados y atrapo 2 suele recuperarse.
              * posicion.
  entorno     Puntos implicitos del equipo segun el mercado, en nivel y contra los
              que solia tener, mas el spread (quien va ganando corre mas).
  rival       Lo que esa defensa permite a la posicion, encogido hacia la liga.
  bajas       Volumen de los companeros ausentes y cambio de QB (qb.py). El reparto
              se ESTIMA con datos: por cada 10% de targets que falta, los demas suben
              ~2%, no 8% como suponia la version anterior.
  clima       Mismas variables que el modelo de partido, un vector por mercado, con
              un prior que las encoge a 0: hay pocos partidos con nieve o lluvia fuerte
              y sin freno el modelo "aprendia" +19% de carrera por un punado de juegos.

Los coeficientes se estiman con una regresion Poisson (enlace log) con log(base)
como offset y penalizacion ridge. Para yardas no es "Poisson" literal: es un
estimador consistente de la media (quasi-Poisson); la dispersion se modela aparte.

Distribucion para calcular P(over):
  * Conteos (recepciones, TD, FG): binomial negativa, Var = mu + mu^2/r.
  * Yardas, completos y puntos de pateador: distribucion empirica de Y/mu por
    tramos de mu. Tienen colas que una formula no captura (p.ej. los completos:
    el QB que sale lesionado en el 2o cuarto arrastra la media hacia abajo y la
    binomial negativa subestimaba el over ~4 puntos).
  * TD en cualquier momento: la probabilidad de 1+ se recalibra con una logistica
    sobre los datos de entrenamiento (la formula decia 8% cuando pasaba 15%).
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit, logit

from .weather_effects import weather_matrix, WX_FEATURES

POS_GROUP = {"QB": "QB", "RB": "RB", "FB": "RB", "WR": "WR", "TE": "TE", "K": "K"}

# mercado: (columna, posiciones elegibles, tipo de distribucion, columna de volumen para filtrar, minimo)
MARKETS = {
    "passing_yards":   ("passing_yards", ["QB"], "ratio", "attempts", 20),
    "completions":     ("completions", ["QB"], "ratio", "attempts", 20),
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

# columnas de volumen que corrigen la base de cada mercado
VOLUME = {
    "passing_yards": ["attempts"], "completions": ["attempts"], "passing_tds": ["attempts", "passing_yards"],
    "rushing_yards": ["carries"], "receiving_yards": ["targets", "receiving_air_yards"],
    "receptions": ["targets", "receiving_air_yards"], "rush_rec_yards": ["touches", "targets", "carries"],
    "anytime_td": ["touches", "targets", "carries", "rush_rec_yards"],
    "kicking_points": ["kick_att"], "fg_made": ["kick_att", "kicking_points"],
}
QB_KICKER_MARKETS = {"passing_yards", "completions", "passing_tds", "kicking_points", "fg_made"}
K_SHRINK = 2.0        # partidos "de media de la posicion" que se agregan a cada EWMA
LONG_HALF_LIFE = 16
# desviacion estandar a priori de cada coeficiente (en log): que tan grande es creible
PRIOR_SD = {"clima_wet": 0.05, "clima_heavy": 0.05, "clima_wind": 0.007, "clima_snow": 0.05, "clima_cold": 0.003}
PRIOR_SD_DEFAULT = 0.5
# Ausencias: solo cuentan jugadores con volumen real. Uno de 1 target por juego puede
# jugar y no aparecer en las estadisticas, y no es una baja.
MIN_ABSENT = {"targets": 2.5, "carries": 4.0}


def _ewm(d: pd.DataFrame, cols: list, hl: float) -> pd.DataFrame:
    """EWMA por jugador. d debe venir ordenado por jugador y fecha con indice 0..n-1."""
    m = d[cols].astype(float).groupby(d.player_id, sort=False).ewm(halflife=hl, ignore_na=True).mean()
    return m.reset_index(level=0, drop=True).sort_index()


def add_features(pg: pd.DataFrame, hl: float = 4.0) -> pd.DataFrame:
    """Calcula para cada fila jugador-partido solo con informacion PREVIA."""
    d = pg[pg.position.isin(POS_GROUP)].copy()
    d["pos"] = d.position.map(POS_GROUP)
    d = d.sort_values(["player_id", "kickoff_utc"]).reset_index(drop=True)
    d["touches"] = d.carries.fillna(0) + d.receptions.fillna(0)
    for c in ["kicking_points", "kick_att", "fg_made", "receiving_air_yards", "qb_delta"]:
        if c not in d:
            d[c] = np.nan
    d["td_count"] = d.td_count.fillna(0)
    d["implied_pts"] = np.where(d.is_home == 1, d.total_line / 2 + d.spread_line / 2,
                                d.total_line / 2 - d.spread_line / 2)
    stat_cols = sorted({m[0] for m in MARKETS.values()} | {v for vs in VOLUME.values() for v in vs})
    g = d.groupby("player_id", sort=False)
    alpha = 1 - 0.5 ** (1 / hl)
    ewm_after = _ewm(d, stat_cols + ["implied_pts"], hl)       # incluye el partido de la fila
    lng_after = _ewm(d, stat_cols, LONG_HALF_LIFE)
    prev = pd.concat([ewm_after.add_prefix("ewm_"), lng_after.add_prefix("lng_")], axis=1)
    d = pd.concat([d, prev.groupby(d.player_id, sort=False).shift(1)], axis=1)   # shift: solo lo anterior
    g = d.groupby("player_id", sort=False)
    d["n_prev"] = g.cumcount()
    # n efectivo de la EWMA: sum(w)^2 / sum(w^2) aprox -> crece y satura en ~(2-a)/a
    a = alpha
    n = d.n_prev.to_numpy(float)
    d["n_eff"] = np.where(n > 0, (1 - (1 - a) ** n) ** 2 / (a ** 2) * (a * (2 - a)) / (1 - (1 - a) ** (2 * n) + 1e-12), 0)
    d["days_since"] = g.kickoff_utc.diff().dt.days
    d["prev_team"] = g.team.shift(1)
    d["team_spread"] = np.where(d.is_home == 1, d.spread_line, -d.spread_line)  # + = favorito
    d["qb_delta"] = d.qb_delta.fillna(0)
    return add_defense(add_absences(d, ewm_after))


def add_absences(d: pd.DataFrame, ewm_after: pd.DataFrame) -> pd.DataFrame:
    """miss_targets / miss_carries: volumen ausente respecto al que si juega.

    Compara la plantilla del partido anterior del equipo (misma temporada) con la de
    hoy. En la historia "juega" = aparece en las estadisticas; en la jornada futura
    se usa p_play (0 a 1), asi que un jugador en duda cuenta como media baja.
    Quien ya faltaba el partido anterior no cuenta: su ausencia ya esta en los
    promedios recientes de sus companeros.
    """
    here = d.p_play.fillna(1.0) if "p_play" in d else pd.Series(1.0, index=d.index)
    vol = {}
    for c, positions in [("targets", ["WR", "TE", "RB"]), ("carries", ["RB"])]:
        vol[c] = ewm_after[c].where(d.pos.isin(positions)).fillna(0)
    tg = d[["team", "season", "game_id", "kickoff_utc"]].drop_duplicates(["team", "game_id"])
    tg = tg.sort_values(["team", "kickoff_utc"])
    tg["prev_game"] = tg.groupby(["team", "season"]).game_id.shift(1)
    prev = d[["game_id", "team", "player_id"]].assign(**vol).rename(columns={"game_id": "prev_game"})
    x = tg.dropna(subset=["prev_game"]).merge(prev, on=["prev_game", "team"])
    x = x.merge(d[["game_id", "team", "player_id"]].assign(here=here), on=["game_id", "team", "player_id"], how="left")
    x["here"] = x.here.fillna(0.0)
    out = tg[["game_id", "team"]].copy()
    for c, floor, cap in [("targets", 8.0, 1.0), ("carries", 6.0, 1.5)]:
        miss = (x[c].where(x[c] >= MIN_ABSENT[c], 0) * (1 - x.here)).groupby([x.game_id, x.team]).sum()
        act = (x[c] * x.here).groupby([x.game_id, x.team]).sum()
        ratio = np.log1p((miss / act.clip(lower=floor)).clip(0, cap)).rename(f"miss_{c}").reset_index()
        out = out.merge(ratio, on=["game_id", "team"], how="left")
    d = d.merge(out, on=["game_id", "team"], how="left")
    d[["miss_targets", "miss_carries"]] = d[["miss_targets", "miss_carries"]].fillna(0)
    return d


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


def shrunk(df: pd.DataFrame, col: str, pos_mean: dict, long: bool = False) -> np.ndarray:
    """EWMA del jugador encogida hacia la media de su posicion."""
    pm = df.pos.map(pos_mean).astype(float)
    n = np.minimum(df.n_prev, 30) if long else df.n_eff
    ew = df[f"{'lng' if long else 'ewm'}_{col}"].fillna(pm)
    return np.asarray((n * ew + K_SHRINK * pm) / (n + K_SHRINK), float)


@dataclass
class MarketModel:
    market: str
    pos_means: dict                     # {columna: {posicion: media}}
    dist: str
    coef: dict = field(default_factory=dict)
    dispersion: float = np.nan          # binomial negativa
    ratio_bins: np.ndarray | None = None
    ratio_samples: list = field(default_factory=list)
    calib: tuple | None = None          # (a, b) de la logistica, solo anytime_td

    # ---------------------------------------------------------------- media
    def base(self, df: pd.DataFrame) -> np.ndarray:
        col = MARKETS[self.market][0]
        return np.maximum(shrunk(df, col, self.pos_means[col]), 0.05)

    def design(self, df: pd.DataFrame) -> pd.DataFrame:
        """Una columna por coeficiente. El prefijo dice a que factor pertenece."""
        col = MARKETS[self.market][0]
        X = {"const": np.ones(len(df))}
        X["nivel_largo_plazo"] = np.log(np.maximum(shrunk(df, col, self.pos_means[col], long=True), 1e-6)
                                        / self.base(df)).clip(-2, 2)
        for v in VOLUME[self.market]:
            floor = 0.05 * np.nanmean(list(self.pos_means[v].values()))
            pm = np.maximum(df.pos.map(self.pos_means[v]).astype(float), floor)
            X[f"nivel_{v}"] = np.log(np.maximum(shrunk(df, v, self.pos_means[v]), floor) / pm).clip(-2.5, 2.5)
        for p in sorted(self.pos_means[col])[1:]:
            X[f"nivel_pos_{p}"] = (df.pos == p).astype(float)
        X["entorno_relativo"] = np.log((df.implied_pts / df.ewm_implied_pts).clip(0.5, 2))
        X["entorno_puntos"] = np.log(df.implied_pts.clip(8, 45) / 22.5)
        X["entorno_spread"] = df.team_spread / 10
        X["rival"] = df[f"def_{col}"]
        X["bajas_targets"] = df.miss_targets
        X["bajas_acarreos"] = df.miss_carries
        if self.market not in QB_KICKER_MARKETS:  # en los del propio QB seria contarlo doble
            X["bajas_qb"] = df.qb_delta / 10
        W = weather_matrix(df)
        for i, f in enumerate(WX_FEATURES):
            X[f"clima_{f}"] = W[:, i]
        return pd.DataFrame({k: np.asarray(v, float) for k, v in X.items()}).fillna(0.0)

    def mean(self, df: pd.DataFrame) -> np.ndarray:
        X = self.design(df)
        return self.base(df) * np.exp(np.clip(X.to_numpy() @ np.array([self.coef[c] for c in X]), -4, 4))

    def factor(self, df: pd.DataFrame, prefix: str) -> np.ndarray:
        """Cuanto multiplica a la proyeccion un grupo de coeficientes (1 = nada)."""
        X = self.design(df)
        cols = [c for c in X if c.startswith(prefix)]
        return np.exp(X[cols].to_numpy() @ np.array([self.coef[c] for c in cols]))

    # -------------------------------------------------------- probabilidades
    def p_over(self, mu: float, line: float) -> tuple[float, float]:
        """(P(Y > line), P(Y == line))."""
        if self.dist == "negbin":
            r = self.dispersion
            p = r / (r + mu)
            if np.isfinite(line) and float(line).is_integer():
                return float(stats.nbinom.sf(line, r, p)), float(stats.nbinom.pmf(line, r, p))
            over = float(stats.nbinom.sf(np.floor(line), r, p))
            if self.calib and np.floor(line) == 0:
                over = float(expit(self.calib[0] + self.calib[1] * logit(np.clip(over, 1e-6, 1 - 1e-6))))
            return over, 0.0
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


def fit_poisson(X: pd.DataFrame, y: np.ndarray, offset: np.ndarray) -> np.ndarray:
    """Regresion Poisson con ridge, por Newton-Raphson.

    Minimiza  suma(mu - y*log mu) + phi/2 * suma((beta/sd)^2),  mu = exp(offset + X beta).
    phi es la dispersion (varianza/media). Multiplicar la penalizacion por phi es lo
    que hace que el prior pese lo correcto: las yardas son ~20 veces mas ruidosas
    que una Poisson y sin phi los datos parecerian 20 veces mas informativos.
    """
    A = X.to_numpy()
    sd = np.array([1e3 if c == "const" else PRIOR_SD.get(c, PRIOR_SD_DEFAULT) for c in X])
    beta = np.zeros(A.shape[1])
    for _ in range(50):
        mu = np.exp(offset + np.clip(A @ beta, -4, 4))
        phi = float(((y - mu) ** 2 / np.maximum(mu, 1e-6)).mean())
        pen = phi / sd ** 2
        step = np.linalg.solve(A.T @ (mu[:, None] * A) + np.diag(pen), A.T @ (y - mu) - pen * beta)
        beta += step
        if np.abs(step).max() < 1e-7:
            break
    return beta


def fit_logistic(z: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """P = expit(a + b*z). Con a=0, b=1 no corrige nada."""
    A, w = np.column_stack([np.ones(len(z)), z]), np.array([0.0, 1.0])
    for _ in range(25):
        q = expit(A @ w)
        w = w + np.linalg.solve(A.T @ ((q * (1 - q))[:, None] * A), A.T @ (y - q))
    return float(w[0]), float(w[1])


def fit_market(train: pd.DataFrame, market: str) -> MarketModel:
    col, _, dist, _, _ = MARKETS[market]
    t = train[eligible(train, market) & train[col].notna()]
    m = MarketModel(market, {c: t.groupby("pos")[c].mean().to_dict() for c in {col, *VOLUME[market]}}, dist)
    X = m.design(t)
    beta = fit_poisson(X, t[col].clip(lower=0).to_numpy(float), np.log(m.base(t)))
    m.coef = dict(zip(X.columns, beta))
    mu, yy = m.mean(t), t[col].to_numpy(float)
    if dist == "negbin":
        # momentos: Var(Y) = mu + mu^2/r  ->  r = sum(mu^2) / sum((y-mu)^2 - mu)
        excess = ((yy - mu) ** 2 - mu).sum()
        m.dispersion = float(np.clip((mu ** 2).sum() / max(excess, 1e-6), 0.5, 500))
        if market == "anytime_td":
            r = m.dispersion
            m.calib = fit_logistic(logit(stats.nbinom.sf(0, r, r / (r + mu))), (yy > 0).astype(float))
    else:
        m.ratio_bins = np.quantile(mu, np.linspace(0, 1, 6))
        m.ratio_bins[0], m.ratio_bins[-1] = -np.inf, np.inf
        idx = np.clip(np.searchsorted(m.ratio_bins, mu) - 1, 0, 4)
        m.ratio_samples = [np.sort(yy[idx == i] / mu[idx == i]) for i in range(5)]
    m.n_train = len(t)
    return m


def fit_all(features: pd.DataFrame, cutoff, seasons_back: int = 5) -> dict:
    cutoff = pd.Timestamp(cutoff)
    tr = features[(features.kickoff_utc < cutoff) &
                  (features.kickoff_utc >= cutoff - pd.DateOffset(years=seasons_back))]
    return {mk: fit_market(tr, mk) for mk in MARKETS}

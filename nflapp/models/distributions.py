"""Distribuciones discretas de margen y total con numeros clave.

Problema: el margen de la NFL no es normal. Como los puntos llegan en paquetes
de 3 y 7, ~15% de los partidos terminan por exactamente 3 y ~9% por 7. Una
normal continua reparte esa masa de forma pareja y subestima el valor de
"comprar" medio punto alrededor del 3.

Metodo (reponderacion por numeros clave):
  1. Para cada partido historico tomamos la normal N(mu_i, sigma) del modelo,
     discretizada en enteros: q_i(k) = Phi((k+.5-mu_i)/s) - Phi((k-.5-mu_i)/s).
  2. Frecuencia esperada bajo la normal: E(k) = sum_i q_i(k).
     Frecuencia observada: O(k) = #partidos con margen k.
  3. Peso de cada numero: r(k) = (O(k)+c) / (E(k)+c)   (c suaviza numeros raros).
  4. Para un partido nuevo: p(k) proporcional a q(k) * r(k).
Como r(k) se estima *condicionado* a las predicciones, no "copia" la
distribucion incondicional: solo corrige la forma alrededor de cada media.
Los empates (k=0) casi no existen por la prorroga: r(0) lo captura solo.
Lo mismo se hace con el total (37, 41, 44, 47, 51 son mas frecuentes).
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr


@dataclass
class KeyNumberDist:
    support: np.ndarray
    weights: np.ndarray
    sigma: float

    @classmethod
    def fit(cls, mu: np.ndarray, actual: np.ndarray, sigma: float, lo: int, hi: int, smooth: float = 3.0):
        k = np.arange(lo, hi + 1)
        mu = np.asarray(mu, float)[:, None]
        q = ndtr((k + 0.5 - mu) / sigma) - ndtr((k - 0.5 - mu) / sigma)
        expected = q.sum(0)
        observed = np.bincount(np.clip(np.asarray(actual, int) - lo, 0, hi - lo), minlength=hi - lo + 1)
        r = (observed + smooth) / (expected + smooth)
        return cls(support=k, weights=r, sigma=sigma)

    def _raw(self, c: float) -> np.ndarray:
        k = self.support
        q = ndtr((k + 0.5 - c) / self.sigma) - ndtr((k - 0.5 - c) / self.sigma)
        p = q * self.weights
        return p / p.sum()

    def _center(self, mu: float) -> float:
        """Centro latente c tal que P(X > mu) = P(X < mu)."""
        k = self.support

        def f(c):
            p = self._raw(c)
            return float(p[k > mu].sum() - p[k < mu].sum())
        try:
            return brentq(f, mu - 8, mu + 8, xtol=1e-4)
        except ValueError:
            return mu

    def pmf(self, mu: float) -> np.ndarray:
        """Reponderar desplaza el centro (el 3 pesa mas que el 7, p.ej.). Buscamos el
        centro latente c tal que P(X > mu) = P(X < mu): es decir, `mu` es la linea
        JUSTA (50/50 sin contar push), que es exactamente lo que significa una linea
        de apuestas. Asi el reponderado solo cambia la FORMA alrededor de la linea:
        cuanta masa cae en el 3, el 7, etc. -> valor de comprar medio punto.

        La condicion solo distingue medios puntos (entre 43 y 43.5 no hay ningun
        marcador posible), asi que para un mu intermedio interpolamos c. Sin eso, un
        ajuste de -0.4 pts contaba como 0 y uno de -0.6 como un punto entero."""
        lo = np.floor(2 * mu) / 2
        frac = 2 * (mu - lo)
        c = self._center(lo)
        if frac > 1e-9:
            c += frac * (self._center(lo + 0.5) - c)
        return self._raw(c)

    def implied_mu(self, line: float, p_over: float) -> float:
        """Linea justa que implica el mercado cuando las cuotas no son parejas.

        -3 a -130 / +110 no es una linea de -3: la casa piensa en algo cercano a
        -3.4 y lo cobra en la cuota. p_over es la prob. sin vig del lado over/local
        (condicionada a que no haya push). Buscamos el mu que la reproduce."""
        def f(mu):
            win, _, loss = self.p_over(mu, line)
            return win / (win + loss) - p_over
        try:
            return float(brentq(f, line - 6, line + 6, xtol=1e-3))
        except ValueError:
            return line

    # Probabilidades de apuesta ------------------------------------------------
    def p_over(self, mu: float, line: float) -> tuple[float, float, float]:
        """(P(gana over), P(push), P(pierde)) para X > line."""
        p, k = self.pmf(mu), self.support
        win, push = p[k > line].sum(), p[k == line].sum()
        return float(win), float(push), float(1 - win - push)

    def p_cover(self, mu_margin: float, spread_line: float) -> tuple[float, float, float]:
        """Local cubre si margen > spread_line (convencion nflverse: spread_line =
        margen esperado del local, p.ej. 3 => local -3)."""
        return self.p_over(mu_margin, spread_line)

    def p_win(self, mu_margin: float) -> float:
        """P(gana el local), repartiendo el empate (raro) a medias."""
        p, k = self.pmf(mu_margin), self.support
        return float(p[k > 0].sum() + 0.5 * p[k == 0].sum())

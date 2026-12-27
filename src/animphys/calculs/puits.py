"""Le puits de potentiel fini : ses états liés, et la solution stationnaire de toute énergie.

Longueurs en nm, énergies en eV, pour un électron par défaut.
"""

from dataclasses import dataclass
from functools import cached_property

import numpy as np
import numpy.typing as npt
from scipy.optimize import brentq

from animphys.calculs.constantes import HBAR, M_E

__all__ = ["PuitsFini"]


@dataclass(frozen=True)
class PuitsFini:
    """Un puits de largeur L centré en 0 : V = 0 pour |x| < L/2, V = V₀ au-delà.

    ``solution(x, E)`` intègre l'équation de Schrödinger stationnaire depuis la gauche, pour
    une énergie E quelconque entre 0 et V₀. À gauche du puits, on ne garde que l'onde
    évanescente exp(κx) ; φ et φ' sont continues, donc tout le reste s'en déduit, et φ
    contient en général à droite l'exponentielle croissante : elle n'est pas normalisable.

    ``ecart(E)`` = φ'(L/2) + κ φ(L/2) est, à un facteur près, le coefficient de cette
    exponentielle. Il s'annule aux énergies propres, et change de signe à chacune.

    ``niveaux`` les calcule par la condition de raccordement de l'état n, qui n'a qu'une
    racine : X = nπ/2 − arcsin(X/R), avec X = kL/2 et R = L√(2mV₀)/2ħ.

    profondeur : V₀ (eV)
    largeur : L (nm)
    m, hbar : masse (eV·fs²/nm²) et ħ (eV·fs)
    """

    profondeur: float
    largeur: float
    m: float = M_E
    hbar: float = HBAR

    @property
    def R(self) -> float:
        """R = L√(2mV₀)/2ħ, le rayon du quart de cercle de la résolution graphique."""
        return float(self._k(self.profondeur)) * self.largeur / 2

    @property
    def nombre(self) -> int:
        """Le nombre d'états liés, ⌈2R/π⌉."""
        return int(np.ceil(2 * self.R / np.pi))

    @cached_property
    def niveaux(self) -> np.ndarray:
        """Les énergies des états liés E₁ < E₂ < … (eV)."""
        X = [
            brentq(
                lambda X, n=n: X - n * np.pi / 2 + np.arcsin(X / self.R),
                (n - 1) * np.pi / 2,
                min(n * np.pi / 2, self.R),
                xtol=1e-14,
            )
            for n in range(1, self.nombre + 1)
        ]
        return self.profondeur * (np.array(X) / self.R) ** 2

    def niveau_infini(self, n: npt.ArrayLike) -> np.ndarray:
        """L'énergie n²π²ħ²/2mL² du puits infini de même largeur (eV)."""
        return (np.asarray(n) * np.pi * self.hbar / self.largeur) ** 2 / (2 * self.m)

    def ecart(self, E: npt.ArrayLike) -> np.ndarray:
        """φ'(L/2) + κ φ(L/2), pour φ(−L/2) = 1 : nul si, et seulement si, E est propre."""
        phi, derivee = self._sortie(E)
        return derivee + self._kappa(E) * phi

    def solution(self, x: npt.ArrayLike, E: float) -> np.ndarray:
        """φ(x) à l'énergie E, évanescente à gauche, avec φ(−L/2) = 1."""
        phi, derivee = self._sortie(E)
        s = np.maximum(np.asarray(x, float) - self.largeur / 2, 0)
        u = self._kappa(E) * s
        rapport = np.divide(np.sinh(u), u, out=np.ones_like(u), where=u > 0)
        return self._morceaux(x, E, phi * np.cosh(u) + derivee * s * rapport)

    def etat(self, x: npt.ArrayLike, n: int) -> np.ndarray:
        """φ_n(x), l'état lié n normalisé (nm^(−1/2)), positif à gauche du puits.

        À droite, l'exponentielle décroissante est écrite seule : dans ``solution``, un
        arrondi sur E_n suffit à faire réapparaître la croissante.
        """
        E = self.niveaux[n - 1]
        kappa = self._kappa(E)
        phi, _ = self._sortie(E)
        s = np.maximum(np.asarray(x, float) - self.largeur / 2, 0)
        # ∫φ² = A² (L + 2/κ)/2, avec A² = 1 + (κ/k)² : A est l'amplitude dans le puits
        norme = (1 + (kappa / self._k(E)) ** 2) * (self.largeur + 2 / kappa) / 2
        return self._morceaux(x, E, phi * np.exp(-kappa * s)) / np.sqrt(norme)

    # ---------- Interne ----------

    def _k(self, E: npt.ArrayLike) -> np.ndarray:
        return np.sqrt(2 * self.m * np.asarray(E, float)) / self.hbar

    def _kappa(self, E: npt.ArrayLike) -> np.ndarray:
        return self._k(self.profondeur - np.asarray(E, float))

    def _sortie(self, E: npt.ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        """φ et φ' en x = L/2."""
        k, kappa, L = self._k(E), self._kappa(E), self.largeur
        phi = np.cos(k * L) + kappa * L * np.sinc(k * L / np.pi)
        return phi, kappa * np.cos(k * L) - k * np.sin(k * L)

    def _morceaux(self, x: npt.ArrayLike, E: float, droite: np.ndarray) -> np.ndarray:
        """φ à gauche et dans le puits, et ``droite`` au-delà."""
        x, k, kappa = np.asarray(x, float), self._k(E), self._kappa(E)
        s = x + self.largeur / 2
        gauche = np.exp(kappa * np.minimum(s, 0))
        puits = np.cos(k * s) + kappa * s * np.sinc(k * s / np.pi)
        return np.select([s < 0, x <= self.largeur / 2], [gauche, puits], droite)

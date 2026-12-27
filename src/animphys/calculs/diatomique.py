"""La capacité thermique d'un gaz parfait diatomique : trois degrés qui se dégèlent.

La molécule est un rotateur rigide, de niveaux ℓ(ℓ+1) k_BΘ_rot dégénérés 2ℓ+1 fois, et un
oscillateur harmonique, de niveaux (n + 1/2) k_BΘ_vib ; ni l'anharmonicité, ni
l'étirement par la rotation, ni les états électroniques excités, ni la dissociation.

Θ_rot = hcB₀/k_B et Θ_vib = hcν/k_B, où B₀ = B_e − α_e/2 est la constante de rotation du
niveau fondamental et ν = ω_e − 2ω_ex_e le nombre d'onde de la transition 0 → 1. Constantes
spectroscopiques : NIST Chemistry WebBook, d'après Huber et Herzberg, *Constants of
Diatomic Molecules* (1979), https://webbook.nist.gov.
"""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy import constants

__all__ = ["GAZ", "Diatomique"]

_K_PAR_CM = 100 * constants.h * constants.c / constants.k  # hc/k_B, en K pour 1 cm⁻¹
_NIVEAUX = 400  # niveaux de rotation sommés : assez pour N₂ et CO jusque vers 30 000 K


def _capacite_niveaux(E: np.ndarray, g: np.ndarray, T: np.ndarray) -> np.ndarray:
    """La variance de l'énergie sur les niveaux E (en K), de poids g, divisée par T² : C/k_B."""
    x = E[:, None] / T
    p = g[:, None] * np.exp(-(x - x[0]))
    p /= p.sum(axis=0)
    moyenne = (p * x).sum(axis=0)
    return (p * (x - moyenne) ** 2).sum(axis=0)


@dataclass(frozen=True)
class Diatomique:
    """Un gaz diatomique, par ses constantes spectroscopiques en cm⁻¹.

    ``ortho`` : la proportion de molécules bloquées sur les niveaux ℓ impairs, quand les
    spins des noyaux l'imposent et que l'échange est trop lent pour se faire ; ``None`` si
    la molécule a accès à tous les niveaux. Pour H₂ ordinaire, 3/4 (ortho) et 1/4 (para).
    ``dissociation`` : la température (K) où la molécule commence à se casser à 1 bar.
    """

    formule: str
    omega_e: float
    omega_exe: float
    B_e: float
    alpha_e: float
    ortho: float | None = None
    dissociation: float | None = None

    @property
    def T_rot(self) -> float:
        """Θ_rot (K)."""
        return _K_PAR_CM * (self.B_e - self.alpha_e / 2)

    @property
    def T_vib(self) -> float:
        """Θ_vib (K)."""
        return _K_PAR_CM * (self.omega_e - 2 * self.omega_exe)

    def rotation(self, T: npt.ArrayLike) -> np.ndarray:
        """La contribution de la rotation à C_V,m/R : de 0 à 1."""
        T = np.atleast_1d(np.asarray(T, float))
        n = np.arange(_NIVEAUX)
        E, g = n * (n + 1) * self.T_rot, 2.0 * n + 1
        if self.ortho is None:
            return _capacite_niveaux(E, g, T)
        para = _capacite_niveaux(E[::2], g[::2], T)
        ortho = _capacite_niveaux(E[1::2], g[1::2], T)
        return (1 - self.ortho) * para + self.ortho * ortho

    def vibration(self, T: npt.ArrayLike) -> np.ndarray:
        """La contribution de la vibration à C_V,m/R : de 0 à 1 (formule d'Einstein)."""
        x = self.T_vib / np.atleast_1d(np.asarray(T, float))
        return (x / 2) ** 2 * (np.exp(-x / 2) * 2 / (-np.expm1(-x))) ** 2

    def capacite(self, T: npt.ArrayLike) -> np.ndarray:
        """C_V,m/R, translation comprise."""
        return 1.5 + self.rotation(T) + self.vibration(T)


#: Les gaz tout prêts. H₂ : à 1 bar, 8 % des molécules sont dissociées à 3000 K.
GAZ = {
    "H2": Diatomique("H$_2$", 4401.213, 121.336, 60.8530, 3.0622, ortho=0.75, dissociation=3000),
    "N2": Diatomique("N$_2$", 2358.57, 14.324, 1.998241, 0.017318),
    "CO": Diatomique("CO", 2169.81358, 13.28831, 1.93128087, 0.01750441),
}

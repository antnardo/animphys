"""Le paquet d'ondes gaussien d'une particule libre : la solution exacte, en nm et fs.

L'impulsion se compte en ħ/nm : sa valeur est alors celle du vecteur d'onde k, en nm⁻¹,
et le produit Δx·Δp se lit directement en ħ.
"""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from animphys.calculs.constantes import HBAR, M_E

__all__ = ["GaussienneLibre"]


@dataclass(frozen=True)
class GaussienneLibre:
    """Une particule libre dont le paquet gaussien est, à t = 0, centré en x = 0 et minimal.

    Ψ(x, 0) est la gaussienne d'écart type Δx (celui de |Ψ|²) multipliée par exp(i p₀x/ħ).
    Chaque composante exp[i(px − E(p)t)/ħ], avec E(p) = p²/2m, évolue seule : |φ(p)|² ne
    change pas, et l'intégrale sur p se calcule :

        Ψ(x, t) = (2πΔx²)^(−1/4) z^(−1/2) exp[−(x − v₀t)²/(4Δx² z)] exp[i(p₀x − E₀t)/ħ]

    avec z = 1 + it/τ, τ = 2mΔx²/ħ et v₀ = p₀/m, la vitesse de groupe.

    delta_x : Δx à t = 0 (nm)
    p0 : impulsion moyenne (ħ/nm)
    m, hbar : masse (eV·fs²/nm²) et ħ (eV·fs) ; un électron par défaut
    """

    delta_x: float
    p0: float
    m: float = M_E
    hbar: float = HBAR

    @property
    def vitesse(self) -> float:
        """La vitesse de groupe v₀ = p₀/m (nm/fs)."""
        return self.hbar * self.p0 / self.m

    @property
    def tau(self) -> float:
        """Le temps d'étalement τ = 2mΔx²/ħ (fs), au bout duquel Δx est multiplié par √2."""
        return 2 * self.m * self.delta_x**2 / self.hbar

    @property
    def delta_p(self) -> float:
        """Δp = ħ/2Δx (ħ/nm), le même à tout instant."""
        return 1 / (2 * self.delta_x)

    def largeur(self, t: float) -> float:
        """Δx à l'instant t (nm) : Δx(0) √(1 + t²/τ²)."""
        return self.delta_x * float(np.hypot(1, t / self.tau))

    def psi(self, x: npt.ArrayLike, t: float = 0.0) -> np.ndarray:
        """Ψ(x, t), en nm^(−1/2)."""
        x = np.asarray(x, float)
        z = 1 + 1j * t / self.tau
        omega = self.hbar * self.p0**2 / (2 * self.m)
        amplitude = (2 * np.pi * self.delta_x**2) ** -0.25 / np.sqrt(z)
        enveloppe = np.exp(-((x - self.vitesse * t) ** 2) / (4 * self.delta_x**2 * z))
        return amplitude * enveloppe * np.exp(1j * (self.p0 * x - omega * t))

    def densite_p(self, p: npt.ArrayLike) -> np.ndarray:
        """|φ(p)|², la densité de probabilité de l'impulsion (p en ħ/nm), d'intégrale 1."""
        ecart = (np.asarray(p, float) - self.p0) / self.delta_p
        return np.exp(-(ecart**2) / 2) / (np.sqrt(2 * np.pi) * self.delta_p)

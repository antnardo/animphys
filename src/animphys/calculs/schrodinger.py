"""Équation de Schrödinger à une dimension dépendant du temps.

Adapté de Jake VanderPlas, « Quantum Python: Animating the Schrodinger Equation »
(2012), https://github.com/jakevdp/pySchrodinger, qui porte la mention :

    author: Jake Vanderplas
    email: vanderplas@astro.washington.edu
    website: http://jakevdp.github.com
    license: BSD
    Please feel free to use and modify this, but keep the above information.

Méthode : décomposition d'opérateurs de Strang (« split-step » de Fourier), et
non Crank-Nicolson. Sur un pas dt, on applique exp(−iV·dt/2ħ) en position,
exp(−iħk²·dt/2m) en vecteur d'onde (après une FFT), puis de nouveau
exp(−iV·dt/2ħ). Chaque facteur est de module 1 : la norme est conservée à
l'arrondi près, et l'erreur est d'ordre 2 en dt. Les demi-pas en position de
deux pas successifs se combinent, d'où un pas complet entre les FFT.

Conséquences à connaître :

- la FFT rend le domaine périodique : un paquet qui sort à droite rentre à
  gauche, d'où les murs ``VINFTY`` aux bords ;
- un potentiel n'agit que par la phase V·dt/ħ, définie modulo 2π : au-delà de
  π, il serait replié sur une valeur plus faible. Le potentiel est donc plafonné à
  πħ/dt, le mur le plus haut que le pas de temps sait représenter.

Plutôt que des murs, on peut border le domaine d'un potentiel absorbant −iΓ(x),
Γ ≥ 0 : le facteur exp(−Γ·dt/2ħ) éteint ce qui sort, et la norme décroît d'autant.
"""

import numpy as np
import numpy.typing as npt

__all__ = [
    "VINFTY",
    "Schrodinger",
    "gauss",
    "gauss_k",
    "set_potentiel_limits",
    "square_barrier",
    "theta",
]

#: Potentiel « infini » des murs, ramené à πħ/dt par le solveur.
VINFTY = 1e6


class Schrodinger:
    """Évolution d'une fonction d'onde ψ(x, t) dans un potentiel V(x).

    Paramètres
    ----------
    x : N abscisses régulièrement espacées
    psi_x0 : fonction d'onde initiale (complexe) en ces N points, à t0
    V_x : potentiel en ces N points (``VINFTY`` pour un mur)
    k0 : plus petit vecteur d'onde de la grille ; par défaut −π/dx, de sorte que
        k parcourt [−π/dx, π/dx[
    hbar, m : constante de Planck réduite et masse (1 par défaut)
    t0 : instant initial
    absorbant : Γ(x) ≥ 0 en ces N points, partie imaginaire −iΓ ajoutée au potentiel
        (par défaut nulle) ; un Γ qui croît doucement vers les bords absorbe les
        ondes sortantes sans les réfléchir
    """

    def __init__(
        self,
        x: npt.ArrayLike,
        psi_x0: npt.ArrayLike,
        V_x: npt.ArrayLike,
        k0: float | None = None,
        hbar: float = 1.0,
        m: float = 1.0,
        t0: float = 0.0,
        absorbant: npt.ArrayLike | None = None,
    ) -> None:
        self.x = np.asarray(x, float)
        psi = np.asarray(psi_x0, complex)
        self.V_x = np.asarray(V_x, float)
        self.N = self.x.size
        self.absorbant = np.zeros(self.N) if absorbant is None else np.asarray(absorbant, float)
        if any(a.shape != (self.N,) for a in (self.x, psi, self.V_x, self.absorbant)):
            raise ValueError(
                "x, psi_x0, V_x et absorbant doivent être des tableaux 1D de même taille."
            )
        if np.any(self.absorbant < 0):
            raise ValueError(
                "Un potentiel absorbant Γ(x) est positif : −iΓ éteint, +iΓ amplifierait."
            )
        self.hbar = hbar
        self.m = m
        self.t = t0
        self.dx = self.x[1] - self.x[0]
        self.dk = 2 * np.pi / (self.N * self.dx)
        self.k0 = -0.5 * self.N * self.dk if k0 is None else k0
        self.k = self.k0 + self.dk * np.arange(self.N)
        self._dt: float | None = None
        self._x_demi_pas = np.ones(self.N, complex)
        self._x_pas = np.ones(self.N, complex)
        self._k_pas = np.ones(self.N, complex)
        self.psi_x = psi
        self._calcule_k_depuis_x()

    # La FFT discrète suppose x et k partant de 0 : on décale les phases pour des
    # grilles commençant en x[0] et k[0], et on normalise pour que ∫|ψ|² dx = Σ|ψ_k|² dk.

    @property
    def psi_x(self) -> np.ndarray:
        return self.psi_mod_x * np.exp(1j * self.k[0] * self.x) * np.sqrt(2 * np.pi) / self.dx

    @psi_x.setter
    def psi_x(self, psi_x: npt.ArrayLike) -> None:
        self.psi_mod_x = (
            np.asarray(psi_x, complex)
            * np.exp(-1j * self.k[0] * self.x)
            * self.dx
            / np.sqrt(2 * np.pi)
        )

    @property
    def psi_k(self) -> np.ndarray:
        return self.psi_mod_k * np.exp(-1j * self.x[0] * self.dk * np.arange(self.N))

    @psi_k.setter
    def psi_k(self, psi_k: npt.ArrayLike) -> None:
        self.psi_mod_k = np.asarray(psi_k, complex) * np.exp(
            1j * self.x[0] * self.dk * np.arange(self.N)
        )

    @property
    def V_effectif(self) -> np.ndarray:
        """Potentiel réellement appliqué : V plafonné à πħ/dt (voir le module)."""
        if self._dt is None:
            return self.V_x.copy()
        return np.minimum(self.V_x, np.pi * self.hbar / self._dt)

    @property
    def dt(self) -> float | None:
        return self._dt

    @dt.setter
    def dt(self, dt: float) -> None:
        if dt == self._dt:
            return
        self._dt = dt
        self._x_demi_pas = np.exp(-0.5 * (1j * self.V_effectif + self.absorbant) / self.hbar * dt)
        self._x_pas = self._x_demi_pas**2
        self._k_pas = np.exp(-0.5j * self.hbar / self.m * self.k**2 * dt)

    def _calcule_k_depuis_x(self) -> None:
        self.psi_mod_k = np.fft.fft(self.psi_mod_x)

    def _calcule_x_depuis_k(self) -> None:
        self.psi_mod_x = np.fft.ifft(self.psi_mod_k)

    def norme(self) -> float:
        """∫|ψ|² dx, conservée par le schéma (sauf ce qu'absorbe Γ)."""
        return float(np.sum(np.abs(self.psi_x) ** 2) * self.dx)

    def time_step(self, dt: float, Nsteps: int = 1) -> None:
        """Avance de ``Nsteps`` pas de durée ``dt`` (rien pour Nsteps = 0)."""
        if Nsteps < 0:
            raise ValueError(f"Nombre de pas négatif : {Nsteps}.")
        if Nsteps == 0:
            return
        self.dt = dt
        self.psi_mod_x *= self._x_demi_pas
        for _ in range(Nsteps - 1):
            self._calcule_k_depuis_x()
            self.psi_mod_k *= self._k_pas
            self._calcule_x_depuis_k()
            self.psi_mod_x *= self._x_pas
        self._calcule_k_depuis_x()
        self.psi_mod_k *= self._k_pas
        self._calcule_x_depuis_k()
        self.psi_mod_x *= self._x_demi_pas
        self._calcule_k_depuis_x()
        self.t += dt * Nsteps


def gauss(x: npt.ArrayLike, a: float, x0: float, k0: float) -> np.ndarray:
    """Paquet d'ondes gaussien normé, de largeur a, centré en x0, de vecteur d'onde k0."""
    x = np.asarray(x, float)
    return (a * np.sqrt(np.pi)) ** (-0.5) * np.exp(-0.5 * ((x - x0) / a) ** 2 + 1j * x * k0)


def gauss_k(k: npt.ArrayLike, a: float, x0: float, k0: float) -> np.ndarray:
    """Transformée de Fourier du paquet ``gauss(x, a, x0, k0)``."""
    k = np.asarray(k, float)
    return (a / np.sqrt(np.pi)) ** 0.5 * np.exp(-0.5 * (a * (k - k0)) ** 2 - 1j * (k - k0) * x0)


def theta(x: npt.ArrayLike) -> np.ndarray:
    """Échelon de Heaviside : 0 si x ≤ 0, 1 si x > 0."""
    return (np.asarray(x) > 0).astype(float)


def square_barrier(
    x: npt.ArrayLike, width: float, height: float, xlim: tuple[float, float] | None = None
) -> np.ndarray:
    """Barrière de hauteur ``height`` entre 0 et ``width`` ; murs hors de ``xlim``."""
    V = height * (theta(x) - theta(np.asarray(x) - width))
    if xlim is not None:
        return set_potentiel_limits(V, x, *xlim)
    return V


def set_potentiel_limits(V: np.ndarray, x: npt.ArrayLike, xmin: float, xmax: float) -> np.ndarray:
    """Met des murs (``VINFTY``) hors de [xmin, xmax] ; modifie et renvoie V."""
    x = np.asarray(x)
    V[(x < xmin) | (x > xmax)] = VINFTY
    return V

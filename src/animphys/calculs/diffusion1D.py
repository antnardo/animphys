"""Équation de la diffusion à une dimension, par un schéma de Crank-Nicolson.

On résout ∂U/∂t = D(x) ∂²U/∂x² + S(x) sur [0, xtot], découpé en N points
x_i = i·dx avec dx = xtot/(N − 1). Crank-Nicolson moyenne les dérivées spatiales
aux instants n et n + 1 : le schéma est inconditionnellement stable et d'ordre 2
en temps et en espace, ce qui permet des pas de temps confortables pour une
démonstration en classe. Revers de la médaille : quand r ≫ 1, les composantes de
petite longueur d'onde (une discontinuité initiale, par exemple) ne sont presque
pas amorties et changent de signe à chaque pas ; réduire dt si le profil oscille.
Avec r_i = D_i·dt/dx², une ligne intérieure s'écrit

    −r/2·U[i−1]ⁿ⁺¹ + (1 + r)·U[i]ⁿ⁺¹ − r/2·U[i+1]ⁿ⁺¹
        = r/2·U[i−1]ⁿ + (1 − r)·U[i]ⁿ + r/2·U[i+1]ⁿ + dt·S[i].

Conditions aux limites, en x = 0 (type0, lim0) et en x = xtot (type1, lim1) :

- ``"dirichlet"`` : la valeur de U est imposée ;
- ``"neumann"`` : le **gradient** ∂U/∂x est imposé (et non le flux : un flux
  thermique j = −λ ∂T/∂x se convertit en gradient −j/λ). Le point fantôme
  U[−1] = U[1] − 2·dx·g donne la ligne (1 + r)·U[0] − r·U[1] = … − 2·r·dx·g ;
- ``"neumann_local"`` : le gradient est une fonction g(t, U_bord), évaluée à
  chaque pas avec l'instant et la valeur au bord du pas précédent (explicite).

Milieux successifs : ``coef = [[x1, D1], [x2, D2], …, [xtot, Dk]]``. Le nœud le
plus proche de chaque frontière x_k porte le bilan de sa maille, à cheval sur les
deux milieux : dx·∂U/∂t = D_{k+1}·(U[i+1] − U[i])/dx − D_k·(U[i] − U[i−1])/dx + dx·S[i].
C'est le bilan thermique lorsque les deux milieux ont la même capacité thermique
volumique ρc (sinon, il faudrait y mettre les conductivités λ = ρc·D).

Le système tridiagonal est résolu à chaque pas par ``scipy.linalg.solve_banded``
(LAPACK).

Mémoire : par défaut chaque pas est gardé (``memoire`` et ``time``), ce qui
permet de relire n'importe quel instant déjà calculé et de suivre l'évolution en
un point (``evolution``) ; pour N = 1 000 points et 10⁵ pas, cela fait 800 Mo.
Avec ``memoire=False``, seuls l'état initial et les instants demandés sont
gardés ; un instant plus ancien non gardé est recalculé depuis l'état initial,
sans perdre l'état courant.
"""

import bisect
import math
import warnings
from collections.abc import Callable, Sequence
from itertools import pairwise

import numpy as np
import numpy.typing as npt
from scipy.linalg import solve_banded

__all__ = ["TYPES_LIMITES", "Diffusion1D", "Limite"]

TYPES_LIMITES = ("dirichlet", "neumann", "neumann_local")

#: Valeur d'une condition aux limites : un nombre, ou g(t, U_bord) pour ``neumann_local``.
Limite = float | Callable[[float, float], float]

_Parametres = tuple[
    float, list[tuple[float, float]], str, Limite, str, Limite, npt.ArrayLike | None
]

# Tolérance relative sur dt pour décider qu'un instant demandé est déjà atteint :
# t = ti + n·dt est recalculé à partir de n, sans accumuler d'erreur d'arrondi.
_TOLERANCE_PAS = 1e-9


class Diffusion1D:
    """Solveur de l'équation de la diffusion 1D (Crank-Nicolson).

    Usage ::

        diffusion = Diffusion1D(N, xtot=1)
        diffusion.config(dt=0.01, coef=[[0.5, D1], [1, D2]],
                         type0="dirichlet", lim0=310, type1="neumann", lim1=0)
        diffusion.set_initial_conditions(U0, ti=0)
        U5 = diffusion(5)  # intègre jusqu'à t = 5
        U2 = diffusion(2)  # instant déjà calculé : relu en mémoire

    ``config`` et ``set_initial_conditions`` peuvent être appelées dans n'importe
    quel ordre. Les états gardés sont dans ``memoire`` (avec les instants dans
    ``time``) : tous les pas si ``memoire`` est vrai, sinon l'état initial et les
    instants demandés ; ``x`` donne les abscisses des N points.
    """

    def __init__(self, N: int, xtot: float = 1.0, memoire: bool = True) -> None:
        if N < 3:
            raise ValueError(f"Il faut au moins 3 points de calcul (N={N}).")
        if xtot <= 0:
            raise ValueError(f"La longueur xtot doit être positive (xtot={xtot}).")
        self.N = N
        self.garde_tout = memoire
        self.xtot = float(xtot)
        self.dx = self.xtot / (N - 1)
        self.x = np.linspace(0.0, self.xtot, N)
        self.dt: float | None = None
        self.U0: np.ndarray | None = None
        self.U = np.zeros(N)
        self.ti = 0.0
        self.t = 0.0
        self.memoire: list[np.ndarray] = []
        self.time: list[float] = []
        self._index: dict[int, int] = {}  # numéro de pas → position dans memoire
        self._pas = 0  # nombre de pas faits depuis ti : t = ti + _pas·dt
        self._parametres: _Parametres | None = None
        self._bande: np.ndarray | None = None  # matrice implicite, au format solve_banded
        self._explicite: np.ndarray | None = None  # sous-, diagonale, sur-diagonale explicites
        self._s = np.zeros(N)  # second membre constant (sources, Dirichlet, Neumann fixe)
        self._limites: tuple[str, Limite, str, Limite] | None = None
        self._r = np.zeros(N)

    # --- configuration ---------------------------------------------------------

    def config(
        self,
        dt: float | None = None,
        coef: Sequence[Sequence[float]] | None = None,
        type0: str | None = None,
        lim0: Limite | None = None,
        type1: str | None = None,
        lim1: Limite | None = None,
        S: npt.ArrayLike | None = None,
    ) -> None:
        """Fixe le pas de temps, les milieux, les conditions aux limites et la source.

        ``coef = [[x1, D1], …, [xtot, Dk]]`` : coefficient D_k jusqu'à l'abscisse
        x_k (dans les unités de xtot). ``S`` : terme source, N valeurs ou un
        nombre. Sans argument, réapplique la configuration précédente.
        """
        if dt is None:
            if self._parametres is None:
                raise ValueError("Aucune configuration précédente à réappliquer.")
            dt, coef, type0, lim0, type1, lim1, S = self._parametres
        if coef is None or type0 is None or type1 is None or lim0 is None or lim1 is None:
            raise ValueError("config : dt, coef, type0, lim0, type1 et lim1 sont obligatoires.")
        for type_limite, valeur in ((type0, lim0), (type1, lim1)):
            self._verifie_limite(type_limite, valeur)
        if dt <= 0:
            raise ValueError(f"Le pas de temps doit être positif (dt={dt}).")
        milieux = [(float(x), float(d)) for x, d in coef]
        self._parametres = (dt, milieux, type0, lim0, type1, lim1, S)
        self.dt = float(dt)
        self._limites = (type0, lim0, type1, lim1)
        source = np.zeros(self.N) if S is None else np.broadcast_to(np.asarray(S, float), self.N)

        self._r = self._coefficients(milieux) * self.dt / self.dx**2
        r = self._r
        # Lignes intérieures : sous-diagonale a, diagonale b, sur-diagonale c (implicite),
        # et d, e, f pour la partie explicite.
        a, b, c = -r / 2, 1 + r, -r / 2
        d, e, f = r / 2, 1 - r, r / 2
        s = self.dt * source.copy()
        for k in range(len(milieux) - 1):
            i = self._indice(milieux[k][0])
            if not 0 < i < self.N - 1:
                raise ValueError(f"La frontière x={milieux[k][0]} tombe sur un bord du domaine.")
            r1, r2 = (milieux[m][1] * self.dt / self.dx**2 for m in (k, k + 1))
            a[i], b[i], c[i] = -r1 / 2, 1 + (r1 + r2) / 2, -r2 / 2
            d[i], e[i], f[i] = r1 / 2, 1 - (r1 + r2) / 2, r2 / 2
        self._ligne_bord(0, type0, lim0, a, b, c, d, e, f, s, source)
        self._ligne_bord(self.N - 1, type1, lim1, a, b, c, d, e, f, s, source)

        self._bande = np.zeros((3, self.N))
        self._bande[0, 1:] = c[:-1]
        self._bande[1] = b
        self._bande[2, :-1] = a[1:]
        self._explicite = np.vstack((d, e, f))
        self._s = s

    @staticmethod
    def _verifie_limite(type_limite: str, valeur: Limite) -> None:
        if type_limite not in TYPES_LIMITES:
            raise ValueError(f"Condition aux limites inconnue {type_limite!r} : {TYPES_LIMITES}")
        if callable(valeur) != (type_limite == "neumann_local"):
            attendu = "une fonction g(t, U)" if type_limite == "neumann_local" else "un nombre"
            raise ValueError(f"La condition {type_limite!r} attend {attendu} (reçu {valeur!r}).")

    def _indice(self, x: float) -> int:
        """Indice du nœud le plus proche de l'abscisse x."""
        return round(x / self.dx)

    def _coefficients(self, milieux: list[tuple[float, float]]) -> np.ndarray:
        """Coefficient de diffusion en chaque nœud, d'après ``coef``."""
        if not math.isclose(milieux[-1][0], self.xtot, rel_tol=1e-9):
            raise ValueError(
                f"La dernière frontière de coef doit valoir xtot={self.xtot} "
                f"(reçu {milieux[-1][0]})."
            )
        frontieres = [x for x, _ in milieux]
        if any(x2 <= x1 for x1, x2 in pairwise(frontieres)):
            raise ValueError(f"Les frontières de coef doivent croître : {frontieres}")
        diffusivites = np.empty(self.N)
        debut = 0
        for x, coefficient in milieux:
            fin = self.N if x == milieux[-1][0] else self._indice(x)
            diffusivites[debut:fin] = coefficient
            debut = fin
        return diffusivites

    def _ligne_bord(
        self,
        i: int,
        type_limite: str,
        valeur: Limite,
        a: np.ndarray,
        b: np.ndarray,
        c: np.ndarray,
        d: np.ndarray,
        e: np.ndarray,
        f: np.ndarray,
        s: np.ndarray,
        source: np.ndarray,
    ) -> None:
        """Remplace la ligne du bord i (0 ou N − 1) par sa condition aux limites."""
        voisin = (c, f) if i == 0 else (a, d)  # coefficients vers le point intérieur
        exterieur = (a, d) if i == 0 else (c, f)  # coefficients vers le point fantôme
        exterieur[0][i] = exterieur[1][i] = 0.0
        if type_limite == "dirichlet":
            b[i], e[i] = 1.0, 0.0
            voisin[0][i] = voisin[1][i] = 0.0
            s[i] = valeur if not callable(valeur) else 0.0
            return
        r = self._r[i]
        b[i], e[i] = 1 + r, 1 - r
        voisin[0][i], voisin[1][i] = -r, r
        s[i] = self.dt * source[i]
        if not callable(valeur):  # "neumann" ; "neumann_local" est évalué à chaque pas
            s[i] += self._terme_gradient(i, valeur)

    def _terme_gradient(self, i: int, gradient: float) -> float:
        """Contribution d'un gradient imposé au second membre de la ligne de bord i."""
        signe = -1.0 if i == 0 else 1.0
        return signe * 2 * self._r[i] * self.dx * gradient

    # --- conditions initiales et intégration -------------------------------------

    def set_initial_conditions(self, U0: npt.ArrayLike, ti: float = 0.0) -> None:
        """Fixe l'état initial (N valeurs) à l'instant ti et vide la mémoire."""
        initial = np.array(U0, dtype=float)
        if initial.shape != (self.N,):
            raise ValueError(f"U0 doit contenir N={self.N} valeurs (forme reçue {initial.shape}).")
        self.U0 = initial
        self.ti = float(ti)
        self.restart()

    def restart(self) -> None:
        """Revient à l'état initial, en gardant la configuration."""
        if self.U0 is None:
            raise ValueError("Définissez d'abord les conditions initiales.")
        self.U = self.U0.copy()
        self._pas = 0
        self.t = self.ti
        self.memoire = []
        self.time = []
        self._index = {}
        self._enregistre()

    def _enregistre(self) -> None:
        """Garde l'état courant, à sa place chronologique dans ``memoire``."""
        position = bisect.bisect_left(self.time, self.t)
        if position < len(self.memoire):  # instant recalculé : les suivants se décalent
            self._index = {pas: i + 1 if i >= position else i for pas, i in self._index.items()}
        self._index[self._pas] = position
        self.memoire.insert(position, self.U.copy())
        self.time.insert(position, self.t)

    def __call__(self, t: float) -> np.ndarray:
        """État à l'instant t : intégré si besoin, sinon relu dans la mémoire.

        L'instant renvoyé est le premier instant calculé ti + n·dt ≥ t ; si t n'est
        pas un multiple de dt, un avertissement le dit.
        """
        if not self.memoire:
            raise ValueError("Définissez d'abord les conditions initiales.")
        if t < self.ti:
            raise ValueError(f"t={t} est antérieur à l'instant initial ti={self.ti}.")
        if self.dt is None:
            raise ValueError("Configurez d'abord le calcul (config).")
        pas_exact = (t - self.ti) / self.dt
        pas = math.ceil(pas_exact - _TOLERANCE_PAS)
        if abs(pas - pas_exact) > _TOLERANCE_PAS:
            warnings.warn(
                f"t={t} n'est pas un multiple de dt={self.dt} : état rendu à "
                f"t={self.ti + pas * self.dt}.",
                stacklevel=2,
            )
        if pas not in self._index:
            if pas < self._pas:  # instant dépassé et non gardé : recalculé depuis le début
                assert self.U0 is not None
                courant = (self.U, self._pas, self.t)
                self.U, self._pas, self.t = self.U0.copy(), 0, self.ti
                self._integre(pas)
                self.U, self._pas, self.t = courant
            else:
                self._integre(pas)
        return self.memoire[self._index[pas]].copy()

    def evolution(self, x: float) -> tuple[np.ndarray, np.ndarray]:
        """Évolution en un point : (instants gardés, U(x, t)), U interpolée entre les
        nœuds. Symétrique de l'appel ``diffusion(t)``, qui rend le profil U(x) à t."""
        if not self.memoire:
            raise ValueError("Définissez d'abord les conditions initiales.")
        if not 0 <= x <= self.xtot:
            raise ValueError(f"x={x} est hors du domaine [0, {self.xtot}].")
        valeurs = np.array([np.interp(x, self.x, U) for U in self.memoire])
        return np.array(self.time), valeurs

    def _integre(self, pas_final: int) -> None:
        """Avance jusqu'au pas ``pas_final``, en gardant chaque état (ou seulement le
        dernier avec ``memoire=False``)."""
        assert self._bande is not None and self._explicite is not None and self.dt is not None
        dt = self.dt
        d, e, f = self._explicite
        while self._pas < pas_final:
            second_membre = e * self.U + self._s
            second_membre[1:] += d[1:] * self.U[:-1]
            second_membre[:-1] += f[:-1] * self.U[1:]
            self._ajoute_gradients_locaux(second_membre)
            self.U = solve_banded((1, 1), self._bande, second_membre, check_finite=False)
            self._pas += 1
            self.t = self.ti + self._pas * dt
            if self.garde_tout or self._pas == pas_final:
                self._enregistre()

    def _ajoute_gradients_locaux(self, second_membre: np.ndarray) -> None:
        """Évalue les gradients ``neumann_local`` à l'instant et sur le bord courants."""
        assert self._limites is not None
        type0, lim0, type1, lim1 = self._limites
        for i, type_limite, valeur in ((0, type0, lim0), (self.N - 1, type1, lim1)):
            if type_limite == "neumann_local" and callable(valeur):
                gradient = valeur(self.t, float(self.U[i]))
                second_membre[i] += self._terme_gradient(i, gradient)

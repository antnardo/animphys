"""Le système à deux niveaux −ε et +ε, non dégénérés, à l'équilibre avec un thermostat.

Tout est sans dimension : la température T* = T/T₀ avec T₀ = ε/k_B,
l'énergie en ε et la capacité thermique en k_B, par particule.
"""

import numpy as np
import numpy.typing as npt
from scipy.optimize import brentq

__all__ = ["T_SCHOTTKY", "capacite", "energie", "populations"]


def populations(T: npt.ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """(p₁, p₂), les probabilités du fondamental −ε et de l'excité +ε."""
    p2 = 1 / (1 + np.exp(2 / np.asarray(T, float)))
    return 1 - p2, p2


def energie(T: npt.ArrayLike) -> np.ndarray:
    """L'énergie moyenne d'une particule, −tanh(1/T*), en ε."""
    return -np.tanh(1 / np.asarray(T, float))


def capacite(T: npt.ArrayLike) -> np.ndarray:
    """La capacité thermique d'une particule, (1/T*²)[1 − tanh²(1/T*)], en k_B."""
    T = np.asarray(T, float)
    return (1 - np.tanh(1 / T) ** 2) / T**2


#: T* au maximum de la capacité thermique (anomalie de Schottky) : x tanh x = 1 avec x = 1/T*.
T_SCHOTTKY: float = 1 / brentq(lambda x: x * np.tanh(x) - 1, 0.5, 2, xtol=1e-14)

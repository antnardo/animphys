"""Les fluctuations de l'énergie de N particules indépendantes, au contact d'un thermostat.

Chaque particule a deux degrés de liberté quadratiques : la loi de Boltzmann donne à son
énergie la densité exp(−e/k_BT)/k_BT, de moyenne k_BT et d'écart type k_BT. L'écart type
relatif de l'énergie totale est donc exactement 1/√N. Avec trois degrés quadratiques (gaz
monoatomique), ce serait √(2/3N) : le même exposant.
"""

import numpy as np

__all__ = ["ecart_relatif", "tirer_energies"]


def tirer_energies(N: int, rng: np.random.Generator) -> np.ndarray:
    """Les énergies de N particules à un instant, en unités de k_BT, tirées au hasard."""
    return rng.exponential(size=N)


def ecart_relatif(mesures: np.ndarray) -> float:
    """L'écart type de mesures répétées, rapporté à leur moyenne."""
    return float(np.std(mesures, ddof=1) / np.mean(mesures))

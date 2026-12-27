"""L'atmosphère isotherme : des particules que la pesanteur tasse et que l'agitation disperse.

À l'équilibre à la température T, la probabilité de présence à l'altitude z est
proportionnelle au facteur de Boltzmann exp(−mgz/k_BT) = exp(−z/H). La loi est la même pour
les molécules de l'air (H ≈ 8 km) et pour les grains d'une émulsion (H ≈ 50 µm), dont la
masse est diminuée de la poussée d'Archimède : c'est l'expérience de Jean Perrin.
"""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy import constants

__all__ = ["PERRIN", "ComptagePerrin", "echelle_gaz", "echelle_grains", "pas_brownien"]

G = 9.81  # m/s²


def echelle_gaz(T: npt.ArrayLike, M: float = 29e-3) -> np.ndarray:
    """La hauteur d'échelle H = RT/Mg d'un gaz parfait (m), M en kg/mol."""
    return constants.R * np.asarray(T, float) / (M * G)


def echelle_grains(rayon: npt.ArrayLike, ecart: float = 206.7, T: float = 293.15) -> np.ndarray:
    """La hauteur d'échelle H = k_BT/m*g de grains sphériques dans un liquide (m).

    m* = (4/3)π r³ × ecart, où ``ecart`` est l'écart des masses volumiques (kg/m³).
    """
    masse = 4 / 3 * np.pi * np.asarray(rayon, float) ** 3 * ecart
    return constants.k * T / (masse * G)


@dataclass(frozen=True)
class ComptagePerrin:
    """Des grains comptés à plusieurs altitudes : ``nombres``, le premier ramené à 100."""

    altitudes: tuple[float, ...]  # en m
    nombres: tuple[float, ...]
    rayon: float  # en m
    ecart: float  # écart des masses volumiques grain − eau, en kg/m³
    T: float  # en K

    @property
    def H(self) -> float:
        """La hauteur d'échelle mesurée : l'inverse de la pente de ln n en fonction de z (m)."""
        return -1 / np.polyfit(self.altitudes, np.log(self.nombres), 1)[0]

    @property
    def avogadro(self) -> float:
        """N_A = RT/m*gH, la constante d'Avogadro déduite de H (mol⁻¹)."""
        return constants.N_A * float(echelle_grains(self.rayon, self.ecart, self.T)) / self.H


#: La série « la plus soignée » de Perrin : 13 000 grains de gomme-gutte, à 20 °C. J. Perrin,
#: « Mouvement brownien et réalité moléculaire », Annales de chimie et de physique, 8e série,
#: 18 (1909), p. 55 (altitudes et nombres) et p. 63 (rayon, densité, N = 70,5·10²²).
PERRIN = ComptagePerrin(
    altitudes=(5e-6, 35e-6, 65e-6, 95e-6),
    nombres=(100, 47, 22.6, 12),
    rayon=0.212e-6,
    ecart=206.7,
    T=293.15,
)


def pas_brownien(
    z: np.ndarray, H: float, hauteur: float, pas: float, rng: np.random.Generator
) -> np.ndarray:
    """Un pas de la chute freinée des particules, agitées par les chocs, entre deux parois.

    Pendant dt, chaque particule descend de v dt et diffuse de √(2D dt) dans un sens ou dans
    l'autre ; ``pas`` est cette longueur √(2D dt), petite devant H et devant la hauteur, et
    H = D/v. Aucune loi de Boltzmann n'est imposée : elle s'établit d'elle-même.
    """
    z = z - pas**2 / (2 * H) + pas * rng.standard_normal(z.shape)
    z = np.abs(z)  # rebond sur le fond
    return hauteur - np.abs(hauteur - z)  # et sur le couvercle

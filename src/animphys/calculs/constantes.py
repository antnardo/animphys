"""ħ et la masse de l'électron dans les unités de l'échelle atomique : nm, fs, eV."""

from scipy import constants

__all__ = ["HBAR", "M_E"]

#: ħ en eV·fs.
HBAR = constants.hbar / constants.e * 1e15
#: Masse de l'électron en eV·fs²/nm² : 1 eV·fs²/nm² vaut e × 10⁻¹² kg.
M_E = constants.m_e / (constants.e * 1e-12)

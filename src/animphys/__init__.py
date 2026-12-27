"""Animations de physique pour l'enseignement, avec matplotlib.

``Animation`` est la classe de base : pause, vitesse, retour au début, curseurs, horloge.
``Interactif`` est une figure à curseurs, sans temps. ``Film`` et ``Trace`` animent un
résultat déjà calculé. Les animations toutes faites sont rangées par domaine :
``animphys.ondes``, ``optique``, ``quantique``, ``phystat``, ``thermo``, ``signal``,
``electrochimie``.
"""

from animphys.animation import STYLE, Animation, Interactif
from animphys.films import Film, Trace

__version__ = "0.1.0"

__all__ = ["STYLE", "Animation", "Film", "Interactif", "Trace"]

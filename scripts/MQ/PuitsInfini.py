"""
Puits infini dépendant du temps

Une superposition d'états stationnaires du puits infini de largeur L. Chaque état
stationnaire tourne dans le plan complexe à sa propre pulsation, proportionnelle à n² :
la densité de probabilité de la superposition évolue au cours du temps, alors que
celle d'un état stationnaire seul ne bouge pas. À gauche, les niveaux n² E1, les états et
leurs probabilités |c_n|² ; à droite, Ψ et |Ψ|², le temps en périodes du fondamental. On
peut changer les poids et les phases des états.

Clic ou espace : pause. + et - : plus vite, moins vite. r : recommencer.

A. Marchand (2015)
"""

import numpy as np

from animphys.quantique import PuitsInfini

PuitsInfini(
    amplitudes=[1, 1, 0, 3],  # poids des états n = 1, 2, 3, 4 (normalisés)
    phases=[0, -np.pi, np.pi / 2, 0],  # phases initiales des états
    largeur=1.0,  # L
    periode=10.0,  # période de l'état fondamental, T = h / E1 = 8 m L² / h
).run()

"""
Marche aléatoire

Une particule fait un pas de longueur a dans une direction tirée au hasard, à chaque
instant : c'est le modèle du mouvement brownien. On tire quelques marches, puis on les
trace l'une après l'autre, chacune de sa couleur. La distance à l'origine ne croît que
comme la racine du nombre de pas.

À droite, le carré de cette distance, r², en fonction du nombre de pas N : chaque marche a
le sien, imprévisible. Quand elles sont finies, la moyenne sur mille autres marches se trace
en noir : <r²> = N a², proportionnel au temps, comme pour une diffusion.

Clic ou espace : pause. + et - : plus vite, moins vite. r : recommencer.

A. Marchand (2015)
"""

import numpy as np

from animphys.phystat import MarcheAleatoire

# ---------- Paramètres ----------
a = 1.0  # longueur d'un pas
nombre_de_pas = 300  # pas d'une marche
nombre_de_marches = 4
nombre_moyen = 1000  # marches de la moyenne <r²>, calculées sans être tracées

rng = np.random.default_rng()

# ---------- Calcul ----------
marches = []
for _ in range(nombre_de_marches):
    x = np.zeros(nombre_de_pas + 1)
    y = np.zeros(nombre_de_pas + 1)
    for i in range(nombre_de_pas):
        theta = rng.uniform(0, 2 * np.pi)  # une direction au hasard
        x[i + 1] = x[i] + a * np.cos(theta)
        y[i + 1] = y[i] + a * np.sin(theta)
    marches.append((x, y))

# La même chose pour mille marches d'un coup : une ligne par marche, une colonne par pas
theta = rng.uniform(0, 2 * np.pi, size=(nombre_moyen, nombre_de_pas))
X = np.cumsum(a * np.cos(theta), axis=1)
Y = np.cumsum(a * np.sin(theta), axis=1)
r2_moyen = np.concatenate([[0], np.mean(X**2 + Y**2, axis=0)])  # 0 au départ

# ---------- Animation ----------
taille = 2.5 * a * np.sqrt(nombre_de_pas)  # quelques fois la distance typique parcourue
limites = (-taille, taille, -taille, taille)
MarcheAleatoire(marches, r2_moyen, nombre_moyen, a, limites=limites, pas_par_image=2).run()

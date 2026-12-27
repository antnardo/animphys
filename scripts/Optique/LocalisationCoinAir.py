"""
Coin d'air : localisation des franges

Une onde plane monochromatique se réfléchit sur les deux miroirs d'un coin d'air
d'angle α : les deux ondes réfléchies font entre elles l'angle 2α et interfèrent dans
tout l'espace, en franges rectilignes d'interfrange λ0/2α, dont l'une passe par l'arête.
Superposer des incidences différentes (source étendue, ondes incohérentes) brouille ces
franges partout, sauf au voisinage des miroirs : en coin d'air, les franges sont
localisées sur le coin. Le champ est centré sur les miroirs ; le second panneau montre
un écran parallèle à leur bissectrice, à la distance z_e, et le contraste qu'on y lit.

Les angles sont vrais, les tailles non : α se compte en degrés, là où un Michelson en
fait des milliradians, et les longueurs en µm. La figure ne dépend que de λ0/α : celle
d'un vrai coin d'air s'en déduit à l'échelle près.

Bouton « Superposer » (touche s) : chaque incidence réglée au curseur i s'ajoute
alors aux précédentes, et l'on voit la moyenne ; « Recommencer » (touche r) repart de
l'incidence courante. Flèches ↑ ↓ : déplacer l'écran. Curseurs : α, λ0, i, z_e
(négatif derrière les miroirs).

A. Marchand (2026)
"""

from animphys.optique import LocalisationCoin

LocalisationCoin(
    angle=3.0,  # α, en degrés
    longueur_onde=550.0,  # λ0, en nm
    incidence=0.0,  # i, en degrés
    ecran=10.0,  # z_e, distance de l'écran à la bissectrice, en µm
    largeur=80.0,  # largeur du champ (x), en µm
    hauteur=80.0,  # hauteur du champ (z), en µm
).run()

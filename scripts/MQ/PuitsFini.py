"""
Quantification par le puits fini

Un électron dans un puits de profondeur V0 et de largeur L. Le seul curseur règle l'énergie E.
À droite, la solution φ(x) de l'équation de Schrödinger stationnaire à cette énergie : à
gauche du puits, on ne garde que l'onde évanescente, puis φ et φ' sont continues. Arrivée à
droite du puits, φ contient en général l'exponentielle croissante : elle diverge, elle n'est
pas normalisable, l'énergie E est interdite.

En montant E, φ part vers +∞, puis vers -∞, puis vers +∞… À chaque changement de côté, une
énergie et une seule la ramène à 0 : c'est un niveau, qui s'inscrit à gauche avec sa fonction
d'onde. En gris, le niveau de même rang dans le puits infini de même largeur, toujours plus
haut. Près d'un niveau, le curseur s'y accroche.

n, ou le bouton : niveau suivant. d : φ ou |φ|². r : effacer les niveaux.
Longueurs en nm, énergies en eV. À essayer : un puits peu profond (V0 = 0,3 eV) garde
toujours un état lié ; V0 = 2,8 eV donne trois états liés (R = 4,3).

A. Marchand
"""

from animphys.quantique import PuitsFini

PuitsFini(
    profondeur=5.0,  # V0, en eV
    largeur=1.0,  # L, en nm
    energie=0.1,  # E au départ, en eV
).run()

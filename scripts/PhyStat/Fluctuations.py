"""
Fluctuations de l'énergie de N particules

N particules indépendantes, au contact d'un thermostat. Le seul curseur règle N, de 1 à
100 000 (échelle logarithmique).

À gauche, l'énergie de chaque particule (les 100 premières), tirée au hasard à chaque image
selon la loi de Boltzmann ; en rouge, leur moyenne : celle-ci fluctue d'autant moins que N
est grand. Au milieu, cette énergie mesurée à chaque image, avec la bande 1 ± 1/sqrt(N).

À droite, l'écart type relatif de ces mesures. Les points des N déjà étudiés restent :
essayer 1, 10, 100... et laisser quelques secondes à chacun, ils s'alignent sur 1/sqrt(N).
Pour N = 10^22, on lirait 10^-11 : l'énergie est U, sa moyenne.

Chaque particule a ici deux degrés de liberté quadratiques : l'écart type de son énergie est
égal à sa moyenne kB T, et la loi est exactement 1/sqrt(N).

A. Marchand
"""

from animphys.phystat import Fluctuations

Fluctuations(
    N=10,  # nombre de particules au départ
).run()

"""
Système à deux niveaux

N particules indépendantes, chacune sur le niveau -ε ou +ε, au contact d'un thermostat. Le
seul curseur règle la température, en unités de T0 = ε/kB.

À gauche, les particules sur leurs niveaux, d'après les populations moyennes ; kB T est
tracé sur la même échelle d'énergie. À droite, en fonction de T/T0 : les populations,
l'énergie moyenne -Nε tanh(ε/kB T) et la capacité thermique, pente de la courbe d'énergie.

À basse température, l'agitation thermique ne suffit pas à quitter le fondamental : C -> 0.
À haute température, les populations tendent vers 1/2 chacune, jamais au-delà, et ne
changent plus : C -> 0 aussi. Entre les deux, C est maximale à 0,83 T0, soit
0,42 ΔE/kB avec ΔE = 2ε : c'est l'anomalie de Schottky.

A. Marchand
"""

from animphys.phystat import DeuxNiveaux

DeuxNiveaux(
    temperature=0.3,  # T/T0 au départ (le curseur va de 0,05 à 5)
    N=40,  # particules dessinées
).run()

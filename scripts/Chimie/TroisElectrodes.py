"""
Montage à trois électrodes

Deux électrodes de platine et une électrode au calomel (ECS) dans une solution acide de
Fe3+ et Fe2+. Le générateur impose U = E - E_CE entre l'électrode de travail (ET) et la
contre-électrode (CE) : c'est le seul curseur. On mesure le courant i qui entre dans ET, et
E - E_ref au voltmètre, dont la branche n'est parcourue par aucun courant.

Le même courant traverse les deux électrodes, i pour ET et -i pour CE : le point de
fonctionnement se déplace sur leurs deux courbes i-E, U étant l'écart entre leurs potentiels.
Si U > 0, ET est l'anode ; si U < 0, la cathode. En partant de U = 0 : le couple Fe3+/Fe2+,
le palier de diffusion de ET, puis le mur du solvant, qui laisse i monter jusqu'au palier de CE.

Couleurs : imposé en rose, mesuré en vert, déduit en gris. Potentiels standard à 25 °C et
pH 0 ; surtensions, courant d'échange et courants limites sont des valeurs de modèle.

A. Marchand
"""

from animphys.electrochimie import TroisElectrodes

TroisElectrodes(
    tension=0.0,  # U au départ, en V
    surface=1.0,  # aire de ET, en cm² : palier à 2 mA/cm²
    surface_contre=2.0,  # aire de CE, en cm² : plus grande, elle ne limite pas le courant
    resistance=0.0,  # résistance de la solution, en ohms ; si r > 0, U = E - E_CE + r i
    reference=0.25,  # potentiel de l'ECS, en V/ESH
).run()

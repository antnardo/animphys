"""
Effet tunnel

Un paquet d'ondes gaussien arrive sur une barrière de potentiel plus haute que son
énergie : une partie est réfléchie, une partie traverse. Résolution de l'équation de
Schrödinger dépendant du temps. La ligne pointillée suit le centre d'un paquet libre,
x0 + v0 t. La largeur de la barrière se compte en L = ħ / √(2 m V0), l'ordre de grandeur
de la longueur de décroissance de ψ sous la barrière, tout comme les abscisses. La figure
montre |ψ|, et non |ψ|², où la partie transmise ne se verrait pas. L'énergie du paquet est
tracée face à la barrière, dont le curseur règle la largeur. On peut aussi changer la
hauteur de la barrière, la masse et le paquet.

Clic ou espace : pause. + et - : plus vite, moins vite. r : recommencer.

A. Marchand
"""

from animphys.quantique import Tunnel

Tunnel(
    hauteur=1.5,  # V0 (unités réduites, ħ = 1)
    largeur=3.0,  # largeur de la barrière au départ, en L
    energie=0.2,  # énergie du paquet, en V0
    masse=1.9,  # m
).run()

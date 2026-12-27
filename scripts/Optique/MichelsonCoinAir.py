"""
Michelson en coin d'air : franges d'égale épaisseur

Réglé en coin d'air d'angle α et éclairé sous incidence quasi normale, le Michelson
donne sur les miroirs des franges rectilignes parallèles à l'arête : δ = 2(e + αx),
d'interfrange λ0/2α. En lumière blanche, seules quelques franges colorées entourent la
frange centrale blanche (δ = 0) : ce sont les teintes de Newton, puis le blanc d'ordre
supérieur, gris uniforme, dès que δ dépasse quelques micromètres.

On peut changer la source : "blanc", "carre" (spectre plat de largeur Δλ), "doublet" ou
"mono". Curseurs : α, e (épaisseur au centre du champ), réglage fin (µm), λ0 et Δλ.

A. Marchand (2026), d'après les scripts d'Henri Gonnord (2015)
"""

from animphys.optique import MichelsonCoin

MichelsonCoin(
    spectre="blanc",  # "blanc", "carre", "doublet" ou "mono"
    angle=0.2,  # α, en mrad
    epaisseur=0.0,  # e au centre du champ, en mm
    largeur=10.0,  # largeur du champ sur les miroirs, en mm
).run()

"""
Michelson en lame d'air : anneaux d'égale inclinaison

Éclairé par une source étendue et réglé en lame d'air d'épaisseur e, le Michelson
donne à l'infini des anneaux : δ = 2e cos i, l'ordre au centre vaut p0 = 2e/λ0 et les
anneaux brillants ont pour rayons r_k ≈ f' √(kλ0/e) : ils se resserrent loin du centre.
Quand e diminue, les anneaux rentrent au centre et s'élargissent. Avec le doublet du
sodium, le contraste s'annule quand 2e est un multiple impair de λ0²/2Δλ (anticoïncidence,
e ≈ 0,145 mm), sur tout le champ à la fois.

On peut changer la source : "mono", "doublet" (sodium, Δλ = 0,6 nm) ou "carre"
(spectre plat de largeur Δλ). Curseurs : e, réglage fin (µm), λ0 et Δλ.

A. Marchand (2026), d'après les scripts d'Henri Gonnord (2015)
"""

from animphys.optique import MichelsonLame

MichelsonLame(
    spectre="doublet",  # "mono", "doublet" ou "carre"
    longueur_onde=589.3,  # λ0, en nm
    ecart=0.6,  # Δλ du doublet, en nm
    epaisseur=0.5,  # e, en mm
    focale=1.0,  # f' de la lentille de projection, en m
    rayon=10.0,  # rayon du champ sur l'écran, en cm
).run()

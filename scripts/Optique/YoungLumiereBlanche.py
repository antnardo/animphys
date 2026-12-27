"""
Trous d'Young en lumière blanche : spectre cannelé

Deux trous distants de a, éclairés en lumière blanche, donnent sur un écran à la
distance D une frange centrale blanche (δ = ay/D = 0) bordée de quelques franges
irisées, puis un blanc d'ordre supérieur. Le spectre en un point y est cannelé : il
s'annule pour toutes les longueurs d'onde telles que δ = (m + ½)λ, d'autant plus
nombreuses que δ est grand.

Cliquer sur les franges (ou flèches ← →) choisit le point dont on trace le spectre.
On peut changer le spectre de la source (λ0, largeur Δλ ; Δλ = 0 donne une raie), a et D.

A. Marchand (2026), d'après un script d'Henri Gonnord (2015)
"""

from animphys.optique import YoungLumiereBlanche

YoungLumiereBlanche(
    longueur_onde=580.0,  # λ0, centre du spectre, en nm
    largeur=400.0,  # Δλ, largeur du spectre plat, en nm (400 : le blanc)
    distance_trous=1.0,  # a, en mm
    distance_ecran=1.0,  # D, en m
    champ=5.0,  # demi-largeur du champ sur l'écran, en mm
    position=1.5,  # y du point visé, en mm
).run()

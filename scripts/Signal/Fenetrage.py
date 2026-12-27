"""
Fenêtrage d'un signal

Un cosinus de fréquence f0, échantillonné à fe pendant une durée finie tau : N = fe·tau
points (en haut, les points noirs). L'analyse de Fourier le traite comme s'il se
répétait avec la période tau (pointillés magenta). En bas, le spectre est cadré sur la
bande utile de 0 à fe/2 : les points noirs sont les N/2 fréquences n/tau que la
transformée de Fourier discrète des N échantillons calcule, et la courbe magenta le
spectre continu du signal fenêtré, un sinus cardinal de largeur 1/tau.

Deux curseurs règlent f0 et tau (fe se fixe plus bas) ; le titre donne N et le nombre de périodes
observées, f0·tau. Quand il est entier, la répétition du morceau recolle exactement au
signal, et la transformée discrète ne voit qu'une raie : pas de fuite spectrale. Sinon,
la répétition a un saut, et la raie fuit sur les fréquences voisines. Le bouton ramène
f0 à 10/tau, soit f0·tau = 10. Si l'on prend fe < 2 f0, le spectre montre le repliement : la
raie est à l'image de f0 dans [0, fe/2], et le titre le dit.

A. Marchand
"""

from animphys.signal import Fenetrage

Fenetrage(
    frequence=5.0,  # f0, en Hz
    duree=2.0,  # tau, durée d'observation, en s
    # fe, en Hz : au-dessus de 2 f0, soit > 40 Hz ; N = fe·tau
    echantillonnage=50,
    periodes=10,  # f0·tau rendu par le bouton « Sans fuite »
).run()

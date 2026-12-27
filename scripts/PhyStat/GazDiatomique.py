"""
Capacité thermique d'un gaz diatomique

Le seul curseur règle la température, de 20 à 10 000 K (échelle logarithmique). À droite,
CV,m/R du dihydrogène, entre les paliers 3/2, 5/2 et 7/2. À gauche, les trois mouvements de
la molécule et ce que chacun apporte ; un mouvement gelé est pâle.

- translation : 3/2, jamais gelée, les niveaux d'une boîte macroscopique sont trop serrés ;
- rotation : gelée tant que T est petite devant Theta_rot = 85 K, puis 1 (deux axes) ;
- vibration : gelée tant que T est petite devant Theta_vib = 6000 K, puis 1 (énergies
  cinétique et élastique).

À 300 K, la rotation de H2 n'est pas tout à fait dégelée : 2,46 au lieu de 5/2. Le dernier
palier n'est jamais atteint : au-delà de 3000 K (en pointillés), H2 se dissocie. Pour N2 et
CO, la rotation est dégelée bien avant qu'ils soient gazeux, et la vibration plus tôt.

Calcul exact sur les niveaux de rotation et de vibration ; constantes spectroscopiques du
NIST. H2 est le mélange ordinaire, trois quarts d'ortho et un quart de para.

A. Marchand
"""

from animphys.phystat import GazDiatomique

GazDiatomique(
    gaz="H2",  # ou "N2", "CO"
    temperature=300,  # K, au départ
).run()

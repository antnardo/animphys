"""
Atmosphère isotherme et expérience de Perrin

À gauche, des particules que la pesanteur fait descendre et que les chocs dispersent au
hasard. À droite, leur nombre par tranche d'altitude : parti d'une répartition uniforme
(touche r pour recommencer), il rejoint de lui-même le facteur de Boltzmann exp(-z/H), avec
H = kB T/mg, l'altitude où la densité est divisée par e.

L'air, sur 10 km : le curseur règle T, et H vaut 8,0 km à 273 K.

Le bouton passe à l'émulsion de Perrin (1909), des grains de gomme-gutte de masse apparente
m* dans une cuve de 100 µm : le curseur règle leur rayon. La loi est la même, mais H est
de quelques dizaines de µm, donc mesurable au microscope. Au rayon de Perrin, 0,212 µm, ses
comptages s'affichent : H mesuré donne kB, donc la constante d'Avogadro.

La durée de la mise à l'équilibre n'est pas à l'échelle.

A. Marchand
"""

from animphys.phystat import AtmosphereIsotherme

AtmosphereIsotherme(
    temperature=273,  # de l'air, en K (le curseur va de 30 à 1000 K)
    perrin=False,  # True : commencer par l'émulsion
    N=1500,  # particules
).run()

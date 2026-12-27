"""
Loi de Boltzmann, à partir d'un solide d'Einstein de 18 oscillateurs

Le système est fait de N = 18 oscillateurs quantiques identiques, de niveaux E_n = n ε,
qui se partagent q quanta d'énergie. Il est isolé, donc q ne change pas tout seul. À chaque
échange, un oscillateur tiré au hasard cède un quantum à un autre, tiré au hasard lui aussi : c'est
tout, aucune loi n'est imposée. Pour chaque oscillateur, les 17 autres sont le thermostat.

À gauche, les 18 oscillateurs sur leurs niveaux. À droite, leurs populations :
- en barres, à l'instant présent : elles fluctuent beaucoup ;
- en points, en moyenne sur tous les échanges depuis le dernier changement de température ;
- en trait plein, la loi de Boltzmann p_n = exp(-E_n / kB T) / Z, avec
  q / N = 1 / (exp(ε / kB T) - 1) ;
- en tirets, la loi exacte d'un oscillateur parmi 18, que la moyenne rejoint : l'écart
  à la loi de Boltzmann est dû à la petite taille du thermostat.

Flèche haut : chauffer (ajouter des quanta). Flèche bas : refroidir. a : accélérer ou
ralentir. Clic ou espace : pause. r : recommencer.

A. Marchand (2026)
"""

from animphys.phystat import SolideEinstein

SolideEinstein(
    N=18,  # oscillateurs
    quanta=2,  # énergie initiale de chaque oscillateur, en quanta
    niveaux=9,  # niveaux dessinés : E_0 à E_8, les autres sont regroupés au-dessus
    lent=1,  # échanges entre deux images, au ralenti
    rapide=2000,  # et en accéléré
).run()

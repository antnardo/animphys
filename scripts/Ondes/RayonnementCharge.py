"""
Rayonnement d'une charge accélérée

Une charge accélérée rayonne : à grande distance, son champ électrique est
perpendiculaire à la direction d'observation, décroît en 1/r, et reproduit
l'accélération qu'avait la charge à l'instant retardé t - r/c. Une charge qui oscille
sur une droite ne rayonne pas dans l'axe de son mouvement ; une charge en mouvement
circulaire rayonne dans toutes les directions du plan, en spirale. Les flèches donnent
la direction de E, leur noirceur sa norme (charge non relativiste, v < c/2). On peut
changer le mouvement : "lineaire", "circulaire", ou "souris" (la charge suit le
pointeur : un geste brusque émet une impulsion qui s'éloigne à c).

Clic ou espace : pause. + et - : plus vite, moins vite. r : recommencer.
1, 2, 3 : mouvement linéaire, circulaire, à la souris.

A. Marchand (2025)
"""

from animphys.ondes import RayonnementCharge

RayonnementCharge(
    mouvement="lineaire",  # "lineaire", "circulaire" ou "souris"
    amplitude=0.05,  # amplitude du mouvement, en longueurs d'onde λ = 2πc/ω
    taille=2.5,  # demi-côté de la figure, en λ
).run()

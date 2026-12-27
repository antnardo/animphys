"""
Lignes de champ d'un dipôle oscillant

Le champ électrique exact d'un dipôle p0 cos(ωt) placé en O, dans un plan contenant
l'axe du dipôle. Près du dipôle (r ≪ λ), les lignes sont celles du dipôle statique et
suivent p(t) ; au-delà de r ≈ λ/2π (cercle en tirets), elles se referment, se
détachent et partent à la célérité c : c'est l'onde rayonnée, transverse et en 1/r,
nulle dans l'axe du dipôle. Le sens des lignes alterne d'une boucle à la suivante
(rouge, bleu), à une demi-longueur d'onde d'écart.

Clic ou espace : pause. + et - : plus vite, moins vite. r : recommencer.

DipoleOscillant().instantane(0.1, fichier) enregistre la figure à l'instant 0,1 T.

A. Marchand (2026)
"""

from animphys.ondes import DipoleOscillant

DipoleOscillant(
    taille=1.5,  # demi-côté de la figure, en longueurs d'onde λ
    lignes=7,  # nombre de lignes de champ de chaque sens
    zones=True,  # tracer le cercle r = λ/2π entre zone proche et zone de rayonnement
).run()

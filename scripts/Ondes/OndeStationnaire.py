"""
Onde stationnaire

En haut, une onde progressive sinusoïdale (en bleu) arrive vers la gauche et se réfléchit
sur la paroi en x = 0 ; la réfléchie (en orange) repart vers la droite. En bas, leur somme
(en magenta) ne se propage plus : elle vibre sur place, entre l'enveloppe ±2A|sin kx| (en
tirets). Les nœuds (en noir), espacés de λ/2, restent immobiles ; les ventres (en magenta)
oscillent avec l'amplitude 2A. Le curseur r règle le rapport des amplitudes réfléchie
et incidente : pour r < 1, les nœuds bougent, l'onde n'est plus qu'en partie
stationnaire. Les amplitudes, (1 + r)A aux ventres et (1 - r)A aux nœuds, sont écrites
au-dessus de la somme.

Clic ou espace : pause. + et - : plus vite, moins vite. r : recommencer.
c : montrer ou cacher l'incidente et la réfléchie.

A. Marchand (2026)
"""

from animphys.ondes import OndeStationnaire

OndeStationnaire(
    longueur_onde=1.0,  # λ
    frequence=0.5,  # f, en Hz
    amplitude=1.0,  # A, celle de l'onde incidente
    reflexion=1.0,  # r : 1 pour une réflexion totale (corde fixée en x = 0)
    longueur=2.5,  # longueur représentée, en longueurs d'onde
    composantes=True,  # dessiner l'incidente et la réfléchie
).run()

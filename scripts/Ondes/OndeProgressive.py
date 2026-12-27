"""
Visualisation de la propagation dans le vide

Une onde progressive f(x - ct) se déplace sans se déformer. Les points verts et orange
sont fixes en x : ils ne font que monter et descendre. Le point noir suit l'onde à la
vitesse c. On peut changer la forme de l'onde : "gaussienne", "sinus" ou "amortie".

Clic ou espace : pause. + et - : plus vite, moins vite. r : recommencer.

A. Marchand, d'après un script d'Henri Gonnord (2014)
"""

from animphys.ondes import OndeProgressive

OndeProgressive(
    forme="gaussienne",  # "gaussienne", "sinus" ou "amortie"
    longueur_onde=1.0,  # λ
    frequence=1.0,  # f, en Hz
    amplitude=1.0,  # A
    duree=6.0,  # durée de l'animation, en s
).run()

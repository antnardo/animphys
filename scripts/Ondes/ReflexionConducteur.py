"""
Réflexion sur un conducteur parfait

Une onde plane arrive sous incidence normale sur un conducteur parfait (à droite,
en gris). L'incidente (orange) et la réfléchie (vert) donnent une onde stationnaire
(trait épais) : E est nul en permanence sur le conducteur, B y a un ventre, et leurs
nœuds sont décalés de λ/4. Le courant surfacique j_S (barre noire) oscille sur la
paroi en phase avec B.

Clic ou espace : pause. + et - : plus vite, moins vite. r : recommencer.
c : montrer ou cacher l'incidente et la réfléchie.

A. Marchand (2026)
"""

from animphys.ondes import ReflexionConducteur

ReflexionConducteur(
    longueur=1.5,  # longueur représentée, en longueurs d'onde
    composantes=True,  # dessiner l'incidente et la réfléchie
).run()

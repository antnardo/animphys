"""
Paquet d'ondes dans un milieu dispersif : vitesse de phase et vitesse de groupe

Un paquet d'ondes est une somme d'ondes planes de vecteurs d'onde voisins de k̄. Dans
un milieu dispersif, chacune avance à sa propre vitesse de phase ω(k)/k : les crêtes
défilent à v_φ = ω̄/k̄ (point noir), mais l'enveloppe avance à la vitesse de groupe
v_g = dω/dk (triangle magenta), et le paquet s'étale. À gauche, la relation de dispersion :
v_φ est la pente de la corde, v_g celle de la tangente. On peut changer la relation de
dispersion ("non dispersif", "plasma", "klein-gordon", "gravite", "capillarite",
"schrodinger"), la largeur du spectre (aussi au curseur) et la pulsation de coupure.

Clic ou espace : pause. + et - : plus vite, moins vite. r : recommencer.

A. Marchand (2026), d'après un script d'Henri Gonnord et A. Marchand (2014)
"""

from animphys.ondes import PaquetDispersif

PaquetDispersif(
    # "non dispersif", "plasma", "klein-gordon", "gravite", "capillarite" ou "schrodinger"
    dispersion="plasma",
    largeur=0.08,  # largeur spectrale Δk/k̄ (sans unité)
    coupure=1.0,  # ωc/(c k̄) pour "plasma" et "klein-gordon" (sans unité)
    duree=30.0,  # en périodes T̄ de la porteuse
).run()

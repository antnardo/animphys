"""
Polarisation d'une OPPH en 3D

Les champs E (en magenta) et B (en bleu) d'une onde plane progressive harmonique se
propageant selon x dans le vide. Elle part polarisée rectilignement ; les curseurs
règlent le déphasage φ de Ez par rapport à Ey et l'amplitude de Ez : en phase, la
polarisation est rectiligne ; en quadrature et de même amplitude, elle est
circulaire ; sinon, elle est elliptique.

Clic ou espace : pause. + et - : plus vite, moins vite. r : recommencer.
On fait tourner la vue en glissant la souris.

A. Marchand (2016)
"""

from animphys.ondes import Polarisation

Polarisation(
    Ey=1.0,  # amplitude de la composante Ey
    Ez=1.0,  # amplitude de la composante Ez
    dephasage=0.0,  # phase de Ez par rapport à Ey : 0 rectiligne, π/2 circulaire
    longueur=5.0,  # longueur représentée, en longueurs d'onde
).run()

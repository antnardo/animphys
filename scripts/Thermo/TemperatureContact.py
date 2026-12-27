"""
Température de contact : pourquoi le métal paraît plus froid que le bois

La main et un objet, à la même température ambiante, sont mis en contact. Chacun se
comporte d'abord comme un corps semi-infini : l'interface prend aussitôt la température
T_c = (E1 T1 + E2 T2)/(E1 + E2), où E = √(λ ρ c) est l'effusivité, et n'en bouge plus,
pendant que la chaleur pénètre de part et d'autre sur une profondeur √(D t). C'est T_c
que la peau ressent : proche de 33 °C sur du bois, proche de la température de la pièce
sur de l'acier, dont l'effusivité est cinquante fois plus grande. Résolution de l'équation
de la diffusion par Crank-Nicolson, les flux λ ∂T/∂x raccordés à l'interface.

On peut changer les deux matériaux : "peau", "bois", "polystyrène", "verre", "eau",
"acier", "aluminium" ou "cuivre", et leurs températures initiales.

Clic ou espace : pause. + et - : plus vite, moins vite. r : recommencer.

A. Marchand (2026)
"""

from animphys.thermo import TemperatureContact

TemperatureContact(
    materiau1="peau",  # la main, à gauche
    materiau2="bois",  # l'objet, à droite : essayer "acier"
    T1=33.0,  # température de la peau (°C)
    T2=20.0,  # température de l'objet, celle de la pièce (°C)
    duree=20.0,  # durée simulée (s)
).run()

"""
Effet de peau

Une onde électromagnétique pénètre dans un conducteur ohmique (z > 0) : son champ E
(en magenta) oscille en s'atténuant comme exp(-z/δ) (enveloppe en tirets), et la
densité de courant j = γE a la même allure. B (en bleu, à sa propre échelle) est en
retard de π/4. Le curseur règle la fréquence : l'épaisseur de peau δ = √(2/μ0γω)
diminue comme 1/√f, de 65 µm à 1 MHz à moins d'un micromètre à 5 GHz dans le cuivre.

Clic ou espace : pause. + et - : plus vite, moins vite. r : recommencer.
Boutons : montrer ou masquer E (et j), B et l'enveloppe.

A. Marchand (2026)
"""

from animphys.ondes import EffetPeau

EffetPeau(
    conductivite=6e7,  # γ, en S/m (cuivre)
    frequence=1e7,  # f, en Hz, réglée ensuite au curseur
    profondeur=100e-6,  # profondeur représentée, en m
).run()

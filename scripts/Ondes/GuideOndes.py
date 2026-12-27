"""
Guide d'ondes rectangulaire

Un mode TE_n entre deux plans conducteurs x = 0 et x = a (en haut, vu de dessus) :
E_y = E0 sin(nπx/a) cos(ωt - kz). On trace au choix les lignes de B, des tourbillons
dans le plan (x, z), tangents aux parois, plus serrés là où B est fort ; ou E, qui est
perpendiculaire au plan : ⊙ sortant, ⊗ entrant, de taille proportionnelle à |E|.
En bas, la relation de dispersion des trois premiers modes et le point de
fonctionnement. Sous la coupure ω_n = nπc/a, le mode devient évanescent : il ne se
propage plus et s'éteint sur une profondeur 1/κ. Au-dessus, v_φ > c > v_g et v_φ v_g = c².

Clic ou espace : pause. + et - : plus vite, moins vite. r : recommencer.
Boutons (ou touches 1, 2, 3 et b) : le mode, et le tracé de B ou de E.
Le curseur règle ω/ω_1.

A. Marchand (2026)
"""

from animphys.ondes import GuideOndes

GuideOndes(
    mode=1,  # n, changé ensuite par le bouton ou les touches 1, 2, 3
    pulsation=1.5,  # ω/ω_1, où ω_1 = πc/a est la coupure du mode 1
    longueur=6.0,  # longueur de guide représentée, en a
    trace="B",  # "B" (lignes de champ) ou "E" (⊙ et ⊗), changé par le bouton ou la touche b
).run()

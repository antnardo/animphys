"""
Paquet d'ondes libre et inégalité de Heisenberg

Un électron libre, décrit par un paquet d'ondes gaussien. Le seul curseur règle Δx à t = 0.
À gauche, la partie réelle de Ψ et la densité de probabilité |Ψ|² ; à droite, celle de
l'impulsion, |φ(p)|², et le plan (Δx, Δp), où la zone Δx·Δp < ħ/2 est interdite.

1. L'animation s'ouvre en pause à t = 0. Quand on réduit Δx, Δp augmente : le point glisse
   sur l'hyperbole Δx·Δp = ħ/2, le minimum, que seule une gaussienne atteint.
2. Espace : le temps part. Le paquet avance à la vitesse de groupe p0/m et s'étale, d'autant
   plus vite que Δx était petit ; |φ(p)|² ne change pas, donc Δx·Δp dépasse ħ/2.
3. En pause à la fin, déplacer le curseur compare les étalements au même instant.

Clic ou espace : pause. + et - : plus vite, moins vite. r : retour à t = 0.
Solution exacte : Δx(t) = Δx √(1 + t²/τ²), avec τ = 2mΔx²/ħ. Positions en nm, temps en fs,
impulsions en ħ/nm (1 ħ/nm vaut 1,05e-25 kg.m/s).

A. Marchand
"""

from animphys.quantique import PaquetLibre

PaquetLibre(
    delta_x=1.0,  # Δx au départ, en nm (le curseur va de 0,4 à 2 nm)
    impulsion=5.0,  # p0, en ħ/nm : longueur d'onde 1,3 nm, énergie 0,95 eV
    duree=20.0,  # durée, en fs
).run()

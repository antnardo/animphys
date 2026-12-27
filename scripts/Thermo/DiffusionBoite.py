"""
Diffusion thermique 1D

La température dans une barre isolée à ses deux bouts (pas de flux sortant), à partir
d'une gaussienne centrée, de hauteur Tmax. Résolution de l'équation de la diffusion
∂T/∂t = D ∂²T/∂x² par différences finies explicites, puis animation du profil. On peut
changer la condition initiale (une marche d'escalier est en commentaire) et le pas de
temps.

Clic ou espace : pause. + et - : plus vite, moins vite. r : recommencer.

A. Marchand (2021)
"""

import numpy as np

from animphys import Film

# ---------- Paramètres ----------
L = 1.0  # longueur de la barre (m)
D = 1e-4  # coefficient de diffusion (m²/s)
Nx = 100  # nombre de points de la barre
r = 0.2  # D dt / dx² : le schéma explicite n'est stable que si r < 1/2
Nt = 10_000  # nombre de pas de temps
Tmax = 100.0  # température maximale au départ (°C)

dx = L / (Nx - 1)
dt = r * dx**2 / D
x = np.linspace(0, L, Nx)

# Condition initiale : une gaussienne…
T = Tmax * np.exp(-((x - L / 2) ** 2) / 0.01)
# … ou une marche d'escalier : la moitié gauche à Tmax, la droite à 0
# T = np.where(x < L / 2, Tmax, 0.0)

# ---------- Calcul ----------
profils = [T.copy()]
for _ in range(Nt):
    # T(x, t + dt) = T(x, t) + D dt × (laplacien discret)
    T[1:-1] = T[1:-1] + r * (T[2:] - 2 * T[1:-1] + T[:-2])
    # bouts isolés : pas de flux sortant, donc pente nulle
    T[0] = T[1]
    T[-1] = T[-2]
    profils.append(T.copy())

# ---------- Animation ----------
temps = dt * np.arange(Nt + 1)
Film(
    x,
    profils,
    temps,
    format_temps="$t = {t:.0f}$ s",
    xlabel="$x$ (m)",
    ylabel="$T$ (°C)",
    couleur="#C2185B",
    taille=(15, 8),
    pas_par_image=10,
).run()

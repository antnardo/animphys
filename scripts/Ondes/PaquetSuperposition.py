"""
Construction d'un paquet d'ondes par superposition d'ondes planes

On somme des ondes planes cos(kx - ω(k)t) de vecteurs d'onde voisins de k̄, d'amplitudes
gaussiennes : leur somme est un paquet localisé. Pour la houle en eau profonde,
ω = √(gk) : les crêtes avancent à la vitesse de phase v_φ = ω/k, l'enveloppe à la
vitesse de groupe v_g = dω/dk = v_φ/2. Le diagramme espace-temps le montre : les
crêtes (pente v_φ) naissent à l'arrière du paquet et meurent à l'avant (pente v_g).
On peut changer la relation de dispersion (fonction pulsation), la longueur d'onde,
la largeur du spectre et le nombre d'ondes sommées.

Clic ou espace : pause. + et - : plus vite, moins vite. r : recommencer.

A. Marchand (2026)
"""

import matplotlib.pyplot as plt
import numpy as np

from animphys import Film

# ---------- Paramètres ----------
g = 9.81  # pesanteur, en m/s²
longueur_onde = 100.0  # longueur d'onde de la porteuse λ̄, en m
largeur = 0.08  # largeur du spectre Δk/k̄ (écart type, sans unité)
nombre_ondes = 101  # ondes planes sommées
duree = 200.0  # en s
nombre_images = 401
x = np.arange(-500.0, 1800.0, 2.0)  # positions, en m


def pulsation(k):
    """Relation de dispersion de la houle en eau profonde (k en rad/m, ω en rad/s)."""
    return np.sqrt(g * k)


# ---------- Calcul ----------
k_moyen = 2 * np.pi / longueur_onde
k = k_moyen * (1 + largeur * np.linspace(-4, 4, nombre_ondes))  # les vecteurs d'onde sommés
omega = pulsation(k)
amplitudes = np.exp(-(((k - k_moyen) / (largeur * k_moyen)) ** 2) / 2)
amplitudes = amplitudes / amplitudes.sum()  # le paquet vaut 1 en x = 0 à t = 0

temps = np.linspace(0, duree, nombre_images)
profils = np.zeros((nombre_images, x.size))
for i, t in enumerate(temps):
    for j in range(nombre_ondes):  # la superposition, onde par onde
        profils[i] += amplitudes[j] * np.cos(k[j] * x - omega[j] * t)

v_phase = pulsation(k_moyen) / k_moyen
dk = 1e-6 * k_moyen
v_groupe = (pulsation(k_moyen + dk) - pulsation(k_moyen - dk)) / (2 * dk)
print(f"v_phase = {v_phase:.2f} m/s, v_groupe = {v_groupe:.2f} m/s")

# ---------- Tracé ----------
fig, ax = plt.subplots(num="Diagramme espace-temps du paquet", figsize=(11, 6.5))
ax.imshow(
    profils,
    origin="lower",
    aspect="auto",
    extent=(x[0] / 1000, x[-1] / 1000, 0, duree),
    cmap="RdBu_r",
    vmin=-1,
    vmax=1,
)
ax.plot(
    v_phase * temps / 1000,
    temps,
    "--",
    color="black",
    label=rf"$x = v_\varphi t$ ({v_phase:.1f} m/s)",
)
ax.plot(
    v_groupe * temps / 1000,
    temps,
    "--",
    color="tab:green",
    label=rf"$x = v_g t$ ({v_groupe:.1f} m/s)",
)
ax.set(xlim=(x[0] / 1000, x[-1] / 1000), ylim=(0, duree), xlabel="$x$ (km)", ylabel="$t$ (s)")
ax.set_title("Hauteur de la houle : rouge en crête, bleu en creux")
ax.legend(loc="upper left")

# ---------- Animation ----------
Film(
    x / 1000,
    profils,
    temps,
    format_temps="$t = {t:.0f}$ s",
    xlabel="$x$ (km)",
    ylabel="hauteur",
    ylim=(-1.1, 1.1),
).run()

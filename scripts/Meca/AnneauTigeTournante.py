"""
Anneau sur une tige en rotation

Une tige horizontale de longueur L tourne à vitesse angulaire ω constante autour d'un
axe vertical passant par son extrémité O ; un anneau, lâché sans vitesse à la distance
r0 de l'axe, glisse le long de la tige jusqu'à la butée en r = L. Dans le référentiel de
la tige, seule la force d'inertie d'entraînement m ω² r agit le long de la tige :
r'' = ω² r, d'où r(t) = r0 ch(ωt) sans frottement. Avec un frottement de Coulomb, la
réaction de la tige compense le poids et la force de Coriolis 2 m ω r' : sa norme vaut
m √(g² + (2ω r')²), et r'' = ω² r - f √(g² + (2ω r')²) tant que l'anneau glisse ; il
ne démarre que si ω² r0 > f g. On intègre par solve_ivp, jusqu'à la butée ou jusqu'à
l'arrêt de l'anneau, deux « événements » qui terminent l'intégration ; puis on trace la
trajectoire en spirale vue du référentiel terrestre.

On peut changer ω, r0 et le coefficient de frottement f.

Clic ou espace : pause. + et - : plus vite, moins vite. r : recommencer.

A. Marchand (2026)
"""

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

from animphys import Trace

# ---------- Paramètres ----------
g = 9.81  # pesanteur (m/s²)
omega = 2 * np.pi * 0.5  # vitesse angulaire de la tige (rad/s)
L = 1.0  # longueur de la tige, butée au bout (m)
r0 = 0.25  # position de lâcher (m)
f = 0.2  # coefficient de frottement anneau-tige
duree = 2.0  # durée simulée (s)
dt = 1e-4  # intervalle entre deux points de l'animation (s)


# ---------- Calcul ----------
def butee(t, y, frottement):
    """Nul quand l'anneau atteint la butée r = L."""
    return y[0] - L


def arret(t, y, frottement):
    """Nul quand le frottement arrête l'anneau : il ne repart pas en arrière."""
    return y[1]


butee.terminal = arret.terminal = True
arret.direction = -1


def derivee(t, y, frottement):
    """Dérivées de (r, ṙ) dans le référentiel tournant, tant que l'anneau glisse."""
    r, vr = y
    N = np.sqrt(g**2 + (2 * omega * vr) ** 2)  # réaction normale, par unité de masse
    return [vr, omega**2 * r - frottement * N]  # force axifuge moins frottement


def integrer(frottement):
    """r(t) aux instants t, avec adhérence au départ, arrêt éventuel et butée en r = L."""
    t = np.arange(0, duree, dt)
    r = np.full(len(t), r0)
    if omega**2 * r0 <= frottement * g:  # adhérence : l'anneau ne part pas
        return t, r, None
    sol = solve_ivp(
        derivee,
        [0, duree],
        [r0, 0],
        args=(frottement,),
        events=(butee, arret),
        dense_output=True,
        rtol=1e-10,
        atol=1e-10,
    )
    glisse = t <= sol.t[-1]
    r[glisse] = sol.sol(t[glisse])[0]
    r[~glisse] = sol.y[0, -1]  # au repos, en butée ou arrêté par le frottement
    t_butee = sol.t_events[0][0] if len(sol.t_events[0]) else None
    return t, r, t_butee


t, r_libre, butee_libre = integrer(0.0)
t, r_frotte, butee_frotte = integrer(f)

tau = np.arccosh(L / r0) / omega  # arrivée en butée sans frottement
print(f"Butée sans frottement : t = {butee_libre:.4f} s calculé, argch(L/r0)/ω = {tau:.4f} s")
print(
    f"Butée avec f = {f} : " + (f"t = {butee_frotte:.4f} s" if butee_frotte else "jamais atteinte")
)
avant = t < tau
ecart = np.max(np.abs(r_libre[avant] - r0 * np.cosh(omega * t[avant])))
print(f"Écart maximal à r0 ch(ωt) avant la butée : {ecart * 1000:.3f} mm")

# ---------- Tracé ----------
LIBRE, FROTTE = "#1F4E9E", "#D2691E"  # les couleurs des deux mouvements
valeur_f = f"{f:g}".replace(".", ",")
noms = ["sans frottement", f"frottement $f$ = {valeur_f}"]

plt.rcParams.update({"font.size": 16, "lines.linewidth": 3})
plt.figure("Anneau sur une tige en rotation : r(t)", figsize=(15, 8))
plt.plot(t, r0 * np.cosh(omega * t), "k:", label="$r_0 \\,\\mathrm{ch}(\\omega t)$")
plt.plot(t, r_libre, LIBRE, label=noms[0])
plt.plot(t, r_frotte, FROTTE, label=noms[1])
plt.axhline(L, color="gray", lw=3, label="butée")
plt.ylim(0, 1.1 * L)
plt.xlabel("$t$ (s)")
plt.ylabel("$r$ (m)")
for axe in (plt.gca().xaxis, plt.gca().yaxis):  # virgule décimale
    axe.set_major_formatter(lambda x, _: f"{x:g}".replace(".", ","))
plt.legend()

# ---------- Animation ----------
# Vue du référentiel terrestre, de dessus : la tige a tourné de ωt
chemins = [(r * np.cos(omega * t), r * np.sin(omega * t)) for r in (r_libre, r_frotte)]
Trace(
    chemins,
    limites=(-1.1 * L, 1.1 * L, -1.1 * L, 1.1 * L),
    pas_par_image=100,
    xlabel="$x$ (m)",
    ylabel="$y$ (m)",
    noms=noms,
    couleurs=[LIBRE, FROTTE],
    taille=(15, 8),
).run()

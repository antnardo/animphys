"""
La thermodynamique.

TemperatureContact : deux corps
semi-infinis mis en contact, la température de l'interface et l'effusivité.
"""

import numpy as np

from animphys.animation import BLEU, GRIS, MAGENTA, Animation, nombre
from animphys.calculs.diffusion1D import Diffusion1D

__all__ = ["MATERIAUX", "TemperatureContact", "effusivite", "temperature_contact"]

#: Conductivité λ (W/m/K), masse volumique ρ (kg/m³), capacité thermique massique c
#: (J/kg/K). Peau : base de données IT'IS (itis.swiss/database) ; les autres : Incropera
#: et DeWitt, *Fundamentals of Heat and Mass Transfer*, annexe A, vers 300 K.
MATERIAUX: dict[str, tuple[float, float, float]] = {
    "peau": (0.37, 1109.0, 3391.0),
    "bois": (0.12, 510.0, 1380.0),  # résineux (pin, sapin), à travers les fibres
    "polystyrène": (0.027, 55.0, 1210.0),  # polystyrène extrudé
    "verre": (1.4, 2500.0, 750.0),  # verre à vitre
    "eau": (0.613, 997.0, 4179.0),
    "acier": (63.9, 7832.0, 434.0),  # acier au carbone AISI 1010
    "aluminium": (237.0, 2702.0, 903.0),
    "cuivre": (401.0, 8933.0, 385.0),
}


def effusivite(materiau: str) -> float:
    """Effusivité E = √(λ ρ c), en J/K/m²/s^½."""
    lam, rho, c = MATERIAUX[materiau]
    return float(np.sqrt(lam * rho * c))


def temperature_contact(materiau1: str, T1: float, materiau2: str, T2: float) -> float:
    """Température de l'interface entre deux corps semi-infinis : (E1 T1 + E2 T2)/(E1 + E2)."""
    E1, E2 = effusivite(materiau1), effusivite(materiau2)
    return (E1 * T1 + E2 * T2) / (E1 + E2)


def _sans_zero(valeur, _position):
    """Graduation sans son zéro."""
    return "" if valeur == 0 else f"{valeur:g}"


class TemperatureContact(Animation):
    """Deux corps mis en contact en x = 0 : le profil de température et l'interface.

    La main (materiau1, à x < 0) et l'objet (materiau2, à x > 0) sont assez épais pour
    paraître semi-infinis pendant toute l'animation : l'interface prend aussitôt la
    température (E1 T1 + E2 T2)/(E1 + E2) et n'en bouge plus, pendant que la chaleur
    pénètre de part et d'autre sur une profondeur √(D t), différente dans chaque corps.

    materiau1, materiau2 : clés de MATERIAUX
    T1, T2 : températures initiales (°C)
    duree : durée simulée (s)
    images : nombre d'images de l'animation
    N : nombre de points de calcul

    Le calcul est fait par Diffusion1D, qui raccorde deux milieux en supposant la même
    capacité thermique volumique ρc des deux côtés. Pour qu'il raccorde les flux
    λ ∂T/∂x, chaque corps est décrit dans une coordonnée ξ = x ρc / (ρc)_1, étirée ou
    comprimée selon sa capacité : D y devient E² / (ρc)_1², et la condition de raccord du
    solveur est alors exactement la continuité du flux thermique.
    """

    titre = "Température de contact"

    def __init__(
        self,
        materiau1="peau",
        materiau2="bois",
        T1=33.0,
        T2=20.0,
        duree=20.0,
        images=400,
        N=801,
    ):
        for materiau in (materiau1, materiau2):
            if materiau not in MATERIAUX:
                raise ValueError(f"Matériau inconnu {materiau!r} : {', '.join(MATERIAUX)}")
        self.materiaux = (materiau1, materiau2)
        self.T1, self.T2 = T1, T2
        self.T_contact = temperature_contact(materiau1, T1, materiau2, T2)
        self.N = N
        super().__init__(dt=duree / images, duree=duree, intervalle=30)
        self.preparer(duree)

    # ---------- La physique ----------

    def preparer(self, duree):
        """Les épaisseurs, la coordonnée étirée ξ et le solveur."""
        rhoc = [MATERIAUX[m][1] * MATERIAUX[m][2] for m in self.materiaux]
        diffusivite = [MATERIAUX[m][0] / rc for m, rc in zip(self.materiaux, rhoc, strict=True)]
        # chaque corps, cinq longueurs de diffusion √(D t) au bout de l'animation
        self.epaisseurs = [5 * np.sqrt(D * duree) for D in diffusivite]
        self.etirement = [rc / rhoc[0] for rc in rhoc]  # ξ = x × etirement
        l1, l2 = (e * s for e, s in zip(self.epaisseurs, self.etirement, strict=True))
        D_xi = [D * s**2 for D, s in zip(diffusivite, self.etirement, strict=True)]

        self.diffusion = Diffusion1D(self.N, xtot=l1 + l2, memoire=False)
        dxi = self.diffusion.dx
        # pas du solveur : r = D dt / dξ² ⩽ 1 de chaque côté, pour que Crank-Nicolson
        # n'oscille pas sur la marche de départ ; un nombre entier de pas par image
        self.sous_pas = max(1, int(np.ceil(self.dt * max(D_xi) / dxi**2)))
        self.diffusion.config(
            dt=self.dt / self.sous_pas,
            coef=[[l1, D_xi[0]], [l1 + l2, D_xi[1]]],
            type0="dirichlet",
            lim0=self.T1,
            type1="dirichlet",
            lim1=self.T2,
        )
        self.i_contact = round(l1 / dxi)
        # retour aux vraies abscisses, en mm : x < 0 pour la main, x > 0 pour l'objet
        xi = self.diffusion.x - self.i_contact * dxi
        self.x = 1e3 * np.where(xi < 0, xi / self.etirement[0], xi / self.etirement[1])

    def demarrer(self):
        T0 = np.where(np.arange(self.N) < self.i_contact, self.T1, self.T2).astype(float)
        # la maille de l'interface est pour moitié dans chaque corps
        T0[self.i_contact] = (self.T1 + self.T2) / 2
        self.diffusion.set_initial_conditions(T0, ti=0)
        self.T = T0
        self.images_faites = 0
        self.temps, self.interface = [], []  # à t = 0, le contact n'a pas de température

    def avancer(self, dt):
        self.images_faites += 1
        self.T = self.diffusion(self.images_faites * self.sous_pas * self.diffusion.dt)
        self.temps.append(self.images_faites * dt)
        self.interface.append(float(self.T[self.i_contact]))

    # ---------- Le dessin ----------

    def initialiser(self, fig):
        fig.set_size_inches(15, 8)
        gauche = fig.add_axes((0.07, 0.47, 0.45, 0.46))
        droite = fig.add_axes((0.52, 0.47, 0.45, 0.46), sharey=gauche)
        self.ax_t = fig.add_axes((0.07, 0.1, 0.9, 0.25))
        bas, haut = sorted((self.T1, self.T2))
        marge = 0.1 * (haut - bas)
        nom1, nom2 = self.materiaux
        self.cote1, self.cote2 = self.x <= 0, self.x >= 0  # l'interface est des deux côtés

        (self.profil1,) = gauche.plot(self.x[self.cote1], self.T[self.cote1], color=MAGENTA)
        (self.profil2,) = droite.plot(self.x[self.cote2], self.T[self.cote2], color=BLEU)
        for ax, nom, x_max, couleur in (
            (gauche, nom1, -self.epaisseurs[0], MAGENTA),
            (droite, nom2, self.epaisseurs[1], BLEU),
        ):
            ax.axhline(self.T_contact, color=GRIS, ls="--", lw=1.5)
            ax.set_xlim(*sorted((1e3 * x_max, 0)))
            unite = r"J K$^{-1}$ m$^{-2}$ s$^{-1/2}$"
            ax.set_title(f"{nom}, $E$ = {effusivite(nom):.0f} {unite}", color=couleur, fontsize=18)
            ax.set_xlabel("$x$ (mm)")
        gauche.set_ylabel("$T$ (°C)")
        gauche.set_ylim(bas - marge, haut + marge)
        droite.tick_params(labelleft=False)
        droite.xaxis.set_major_formatter(_sans_zero)  # le 0 est déjà sous le corps de gauche

        (self.courbe,) = self.ax_t.plot([], [], color="k", label="interface (simulation)")
        self.ax_t.axhline(
            self.T_contact, color=GRIS, ls="--", lw=1.5,
            label=rf"$(E_1T_1 + E_2T_2)/(E_1 + E_2)$ = {nombre(self.T_contact, 1)} °C",
        )  # fmt: skip
        self.ax_t.set(xlim=(0, self.duree), ylim=(bas - marge, haut + marge))
        self.ax_t.set_xlabel("$t$ (s)")
        self.ax_t.set_ylabel("$T$ au contact (°C)")
        self.ax_t.legend(loc="best", fontsize=15)
        self.horloge(gauche, "$t$ = {t:.1f} s", position=(0.03, 0.06)).set_fontsize(18)

    def dessiner(self):
        self.profil1.set_ydata(self.T[self.cote1])
        self.profil2.set_ydata(self.T[self.cote2])
        self.courbe.set_data(self.temps, self.interface)
        return self.profil1, self.profil2, self.courbe

"""
La physique statistique : solide d'Einstein, système à deux niveaux, atmosphère isotherme,
fluctuations, marche aléatoire, gaz diatomique.

Les lois exactes sont dans ``animphys.calculs``.
"""

from math import comb

import numpy as np
from matplotlib.patches import FancyArrowPatch

from animphys.animation import Animation, Interactif, nombre
from animphys.calculs import atmosphere, deux_niveaux, fluctuations
from animphys.calculs.atmosphere import PERRIN
from animphys.calculs.diatomique import GAZ
from animphys.films import Trace

# Ce qu'une couleur veut dire dans les figures à un curseur : la température, ce qui est
# calculé à cette température, et ce à quoi on le compare.
CHAUD, CALCULE, REPERE = "#C2185B", "#1F4E9E", "0.35"


class SolideEinstein(Animation):
    """N oscillateurs qui s'échangent des quanta au hasard, et leurs populations.

    N : nombre d'oscillateurs
    quanta : énergie initiale de chaque oscillateur, en quanta ε
    niveaux : niveaux dessinés, E_0 à E_(niveaux-1) ; les autres sont regroupés
    lent, rapide : échanges entre deux images, au ralenti et en accéléré (touche a)
    """

    titre = "Loi de Boltzmann"

    def __init__(self, N=18, quanta=2, niveaux=9, lent=1, rapide=2000):
        self.N, self.quanta, self.niveaux = N, quanta, niveaux
        self.lent, self.rapide = lent, rapide
        self.chauffage = N // 2  # quanta ajoutés ou retirés par une flèche
        self.rng = np.random.default_rng()
        super().__init__(dt=1, pas_par_image=lent, intervalle=150)

    # ---------- La physique ----------

    def demarrer(self):
        self.energies = np.full(self.N, self.quanta)  # le niveau de chaque oscillateur
        self.oublier()

    def oublier(self):
        """Remet à zéro la moyenne dans le temps (après un changement de température)."""
        self.cumul = np.zeros(self.niveaux + 1)
        self.echanges = 0

    def avancer(self, dt):
        """Un oscillateur tiré au hasard cède un quantum à un autre, s'il en a un."""
        i, j = self.rng.integers(self.N, size=2)
        if self.energies[i] > 0:
            self.energies[i] -= 1
            self.energies[j] += 1
        self.cumul += self.populations()
        self.echanges += 1

    def populations(self):
        """Fraction des oscillateurs sur chaque niveau, ceux du haut regroupés en dernier."""
        sur_l_echelle = np.minimum(self.energies, self.niveaux)
        return np.bincount(sur_l_echelle, minlength=self.niveaux + 1) / self.N

    def regrouper(self, p):
        """Les niveaux 0 à niveaux - 1, puis la somme du reste."""
        return np.r_[p[: self.niveaux], 1 - np.sum(p[: self.niveaux])]

    def temperature(self, q):
        """kB T en unités de ε, telle que q / N = 1 / (exp(ε / kB T) - 1)."""
        return 1 / np.log(1 + self.N / q) if q > 0 else 0

    def boltzmann(self, q):
        """Loi de Boltzmann à la température de q quanta."""
        x = q / (self.N + q)  # exp(-ε / kB T)
        return self.regrouper((1 - x) * x ** np.arange(self.niveaux))

    def exacte(self, q):
        """Loi exacte d'un oscillateur parmi N : les N - 1 autres ont les q - n quanta restants."""
        N = self.N
        total = comb(q + N - 1, q)
        p = [comb(q - n + N - 2, q - n) / total if n <= q else 0 for n in range(self.niveaux)]
        return self.regrouper(np.array(p))

    # ---------- Les commandes ----------

    def touche(self, cle):
        """Flèche haut : chauffer ; flèche bas : refroidir ; a : accélérer ou ralentir."""
        if cle == "a":
            self.pas_par_image = self.rapide if self.pas_par_image == self.lent else self.lent
        elif cle == "up":
            np.add.at(self.energies, self.rng.integers(self.N, size=self.chauffage), 1)
            self.oublier()
        elif cle == "down":
            for _ in range(self.chauffage):
                pleins = np.flatnonzero(self.energies)
                if len(pleins) > 0:
                    self.energies[self.rng.choice(pleins)] -= 1
            self.oublier()
        else:
            return False
        return True

    # ---------- Le dessin ----------

    def initialiser(self, fig):
        fig.set_size_inches(15, 8)
        echelle = fig.add_axes((0.03, 0.05, 0.36, 0.87))
        histo = fig.add_axes((0.48, 0.09, 0.5, 0.83))
        n = self.niveaux

        # à gauche, l'échelle des niveaux et les oscillateurs
        self.largeur = 0.25 * (self.N + 1)
        for k in range(n):
            echelle.plot([0, self.largeur], [k, k], color="k", lw=1)
            echelle.text(self.largeur + 0.2, k, f"$E_{k}$", va="center")
        echelle.plot([0, self.largeur], [n, n], color="k", lw=1, ls=":")
        echelle.text(self.largeur + 0.2, n, f"$E_n, n \\geq {n}$", va="center")
        self.points = echelle.scatter([], [], s=130, color="k", zorder=3)
        (self.fleche,) = echelle.plot([], [], color=CHAUD, lw=5)
        self.texte_kT = echelle.text(
            -0.4, 0, "$k_B T$", color=CHAUD, fontsize=18, ha="right", va="bottom"
        )
        echelle.set(xlim=(-1.5, self.largeur + 2), ylim=(-0.6, n + 0.8))
        echelle.axis("off")
        self.titre_echelle = echelle.set_title(" ")

        # à droite, les populations
        self.rangs = np.arange(n + 1)
        self.barres = histo.bar(self.rangs, np.zeros(n + 1), width=0.8, color=CALCULE, alpha=0.3,
                                label="à l'instant présent")  # fmt: skip
        (self.moyenne,) = histo.plot([], [], "o", color="k", label="en moyenne dans le temps")
        (self.theorie,) = histo.plot([], [], color=CHAUD, lw=3.5, label="loi de Boltzmann")
        (self.loi_exacte,) = histo.plot([], [], "--", color="k", lw=1,
                                        label=f"loi exacte pour {self.N} oscillateurs")  # fmt: skip
        histo.set_xticks(self.rangs, [f"$E_{k}$" for k in range(n)] + [f"$\\geq E_{n}$"])
        histo.set_ylabel("population (fraction des oscillateurs)")
        histo.legend(loc="upper right", fontsize=16)
        self.histo = histo
        self.titre_histo = histo.set_title(" ")

    def dessiner(self):
        q = int(self.energies.sum())
        kT = self.temperature(q)

        # l'échelle : les oscillateurs, rangés de gauche à droite sur leur niveau
        rang = np.zeros(self.niveaux + 1, dtype=int)
        xy = []
        for niveau in np.minimum(self.energies, self.niveaux):
            rang[niveau] += 1
            xy.append((0.25 * rang[niveau], niveau))
        self.points.set_offsets(xy)
        haut = min(kT, self.niveaux + 0.5)
        self.fleche.set_data([-0.3, -0.3], [0, haut])
        self.texte_kT.set_position((-0.4, haut))
        self.titre_echelle.set_text(f"{self.N} oscillateurs, {q} quanta")

        # les populations
        for barre, p in zip(self.barres, self.populations(), strict=True):
            barre.set_height(p)
        if self.echanges > 0:
            self.moyenne.set_data(self.rangs, self.cumul / self.echanges)
        self.theorie.set_data(self.rangs, self.boltzmann(q))
        self.loi_exacte.set_data(self.rangs, self.exacte(q))
        self.histo.set_ylim(0, max(0.6, 1.25 * self.boltzmann(q)[0]))
        vitesse = "accéléré" if self.pas_par_image == self.rapide else "ralenti"
        self.titre_histo.set_text(
            f"$k_B T$ = {nombre(kT)} $\\varepsilon$ — {self.echanges} échanges moyennés ({vitesse})"
        )
        return (
            self.points,
            self.fleche,
            self.texte_kT,
            self.moyenne,
            self.theorie,
            self.loi_exacte,
            *self.barres,
        )


class DeuxNiveaux(Interactif):
    """Le système à deux niveaux −ε et +ε, en fonction de la température, seul curseur.

    À gauche, N particules réparties sur les deux niveaux selon leurs populations moyennes
    (arrondies à une particule), l'énergie moyenne et, sur la même échelle, k_B T. À droite,
    en fonction de T/T₀ avec T₀ = ε/k_B, les populations, l'énergie moyenne et la capacité
    thermique : la pente de la tangente à la courbe d'énergie est la capacité, maximale vers
    0,83 T₀. Les lois sont dans ``animphys.calculs.deux_niveaux``.

    temperature : T/T₀ au départ
    N : nombre de particules dessinées
    """

    titre = "Système à deux niveaux"
    T_MIN, T_MAX = 0.05, 5.0

    def __init__(self, temperature=0.3, N=40):
        self.T, self.N = temperature, N
        super().__init__()

    def initialiser(self, fig):
        fig.set_size_inches(15, 8)
        self._niveaux(fig.add_axes((0.06, 0.13, 0.36, 0.84)))
        T = np.linspace(self.T_MIN, self.T_MAX, 1000)
        p1, p2 = deux_niveaux.populations(T)
        axes = [fig.add_axes((0.52, 0.17 + 0.275 * k, 0.45, 0.24)) for k in (2, 1, 0)]
        for ax, nom, courbes in zip(
            axes,
            (r"$\langle N_i\rangle/N$", r"$\langle E\rangle/N\epsilon$", "$C/Nk_B$"),
            ((p1, p2), (deux_niveaux.energie(T),), (deux_niveaux.capacite(T),)),
            strict=True,
        ):
            ax.set(xlim=(0, self.T_MAX), ylabel=nom, xticks=range(6))
            for courbe in courbes:
                ax.plot(T, courbe, color=CALCULE)
        axes[0].set(ylim=(0, 1.05), yticks=[0, 0.5, 1])
        axes[0].text(4.95, 0.68, r"$-\epsilon$", ha="right", va="center", color=CALCULE)
        axes[0].text(4.95, 0.3, r"$+\epsilon$", ha="right", va="center", color=CALCULE)
        axes[1].set(ylim=(-1.1, 0.1), yticks=[-1, 0])
        axes[2].set(ylim=(0, 0.5), yticks=[0, 0.4], xlabel=r"$T/T_0$ avec $T_0=\epsilon/k_B$")
        for ax in axes[:2]:
            ax.tick_params(labelbottom=False)
        axes[2].axvline(deux_niveaux.T_SCHOTTKY, color=REPERE, lw=1.5, ls="--")
        axes[2].text(
            deux_niveaux.T_SCHOTTKY + 0.06,
            0.03,
            f"{nombre(deux_niveaux.T_SCHOTTKY)} $T_0$",
            color=REPERE,
        )
        self.reperes = [ax.axvline(0, color=CHAUD, lw=1.5) for ax in axes]
        (self.tangente,) = axes[1].plot([], [], color="k", lw=2)
        self.points = [
            ax.plot([], [], "o", color=CHAUD, ms=11, zorder=5)[0] for ax in (axes[0], *axes)
        ]
        self.valeur_C = axes[2].text(
            0.98, 0.93, "", transform=axes[2].transAxes, ha="right", va="top", fontsize=17
        )
        self.curseur("T", "$T/T_0$", self.T_MIN, self.T_MAX, couleur=CHAUD)

    def _niveaux(self, ax):
        """Les deux niveaux, leurs particules, et k_B T sur la même échelle d'énergie."""
        ax.set(xlim=(-3.2, 14), ylim=(-1.75, 2.9), yticks=[-1, 0, 1])
        ax.set_yticks([-1, 0, 1], [r"$-\epsilon$", "0", r"$+\epsilon$"], fontsize=18)
        ax.set_xticks([])
        ax.spines[["top", "right", "bottom"]].set_visible(False)
        ax.plot([0, 10.5], [-1, -1], "k", lw=3)
        ax.plot([0, 10.5], [1, 1], "k", lw=3)
        self.particules = ax.scatter([], [], s=90, color=CALCULE, zorder=3)
        self.parts = [ax.text(10.8, y, "", va="center", fontsize=17) for y in (-1, 1)]
        (self.moyenne,) = ax.plot([], [], color=CALCULE, lw=2, ls="--")
        self.nom_moyenne = ax.text(
            10.8, 0, r"$\langle E\rangle/N$", va="center", color=CALCULE, fontsize=17
        )
        (self.barre_kT,) = ax.plot([], [], color=CHAUD, lw=7, solid_capstyle="butt")
        self.nom_kT = ax.text(-1.5, 0, "$k_BT$", color=CHAUD, ha="center", va="bottom", fontsize=18)

    def _places(self, nombre_de_particules, niveau):
        """Les particules d'un niveau, en rangées de vingt au-dessus de son trait."""
        rang = np.arange(nombre_de_particules)
        return np.c_[0.5 + 0.5 * (rang % 20), niveau + 0.14 + 0.18 * (rang // 20)]

    def dessiner(self):
        p1, p2 = (float(p) for p in deux_niveaux.populations(self.T))
        E, C = float(deux_niveaux.energie(self.T)), float(deux_niveaux.capacite(self.T))
        excitees = round(self.N * p2)
        self.particules.set_offsets(
            np.r_[self._places(self.N - excitees, -1), self._places(excitees, 1)]
        )
        for texte, p in zip(self.parts, (p1, p2), strict=True):
            texte.set_text(f"{nombre(100 * p, 0)} %")
        self.moyenne.set_data([0, 10.5], [E, E])
        # près du fondamental, le nom de l'énergie moyenne laisse la place à la population
        self.nom_moyenne.set_y(max(E, -0.72))
        haut = min(-1 + self.T, 2.6)
        self.barre_kT.set_data([-1.5, -1.5], [-1, haut])
        self.nom_kT.set_y(haut + 0.03)

        for repere in self.reperes:
            repere.set_xdata([self.T, self.T])
        for point, y in zip(self.points, (p1, p2, E, C), strict=True):
            point.set_data([self.T], [y])
        cote = np.array([-0.7, 0.7])
        self.tangente.set_data(self.T + cote, E + C * cote)
        self.valeur_C.set_text(f"$C$ = {nombre(C)} $Nk_B$")


class AtmosphereIsotherme(Animation):
    """L'atmosphère isotherme et l'émulsion de Perrin : la même loi, exp(−z/H).

    À gauche, des particules que la pesanteur fait descendre et que les chocs dispersent, au
    hasard ; à droite, leur nombre par tranche d'altitude, comparé à exp(−z/H), qui n'est
    jamais imposé : partie d'une répartition uniforme (touche ``r``), la population y vient
    d'elle-même. Le temps de l'animation n'a pas d'unité, seul l'équilibre est quantitatif.

    Deux situations, que le bouton échange, chacune avec son seul curseur :

    - l'air d'un cylindre de 10 km : la température T ;
    - les grains de gomme-gutte de Perrin dans une cuve de 100 µm : leur rayon r. Au rayon de
      sa série de 13 000 grains, 0,212 µm, ses comptages s'affichent, avec leur ajustement et
      la constante d'Avogadro qu'on en tire (``animphys.calculs.atmosphere.PERRIN``).

    temperature : T de départ (K)
    perrin : commencer par l'émulsion
    N : nombre de particules
    """

    titre = "Atmosphère isotherme"
    HAUTEUR_AIR, HAUTEUR_CUVE = 10e3, 100e-6  # m
    TRANCHES = 20

    def __init__(self, temperature=273.0, perrin=False, N=1500):
        self.T, self.perrin, self.N = temperature, perrin, N
        self.rayon = PERRIN.rayon * 1e6  # en µm
        self.rng = np.random.default_rng()
        super().__init__(dt=1, pas_par_image=15)

    # ---------- La physique ----------

    @property
    def hauteur(self):
        return self.HAUTEUR_CUVE if self.perrin else self.HAUTEUR_AIR

    @property
    def H(self):
        """La hauteur d'échelle (m)."""
        if self.perrin:
            return float(atmosphere.echelle_grains(self.rayon * 1e-6))
        return float(atmosphere.echelle_gaz(self.T))

    @property
    def comptages(self):
        """Vrai quand la figure est réglée sur les grains comptés par Perrin."""
        return self.perrin and abs(self.rayon * 1e-6 - PERRIN.rayon) < 1e-9

    def demarrer(self):
        self.x, self.z = self.rng.uniform(size=(2, self.N))  # z en hauteurs de l'enceinte

    def avancer(self, dt):
        H = self.H / self.hauteur
        pas = min(0.02, 0.3 * H)
        self.z = atmosphere.pas_brownien(self.z, H, 1, pas, self.rng)
        self.x = atmosphere.pas_brownien(self.x, np.inf, 1, pas, self.rng)

    def profil(self):
        """n(z)/n(0) dans chaque tranche, n(0) étant celui de la loi pour N particules."""
        H = self.H / self.hauteur
        compte, _ = np.histogram(self.z, bins=self.TRANCHES, range=(0, 1))
        return compte * self.TRANCHES / self.N * H * (1 - np.exp(-1 / H))

    # ---------- Les commandes ----------

    def basculer(self):
        """De l'air à l'émulsion de Perrin, et retour."""
        self.perrin = not self.perrin
        self._habiller()
        self.recommencer()

    def _construire_curseurs(self):
        super()._construire_curseurs()
        self._habiller()

    # ---------- Le dessin ----------

    def initialiser(self, fig):
        fig.set_size_inches(15, 8)
        self.ax_boite = fig.add_axes((0.07, 0.17, 0.38, 0.76))
        self.ax_boite.set(xlim=(0, 1), ylim=(0, 1), xticks=[])
        (self.points,) = self.ax_boite.plot([], [], "o", ms=3.5, color=CALCULE, alpha=0.7)
        self.ax_n = ax = fig.add_axes((0.51, 0.17, 0.46, 0.76), sharey=self.ax_boite)
        ax.set(xlim=(0, 1.3), xticks=[0, 0.5, 1], xlabel="$n(z)/n(0)$")
        ax.tick_params(labelleft=False)
        self.altitudes = (np.arange(self.TRANCHES) + 0.5) / self.TRANCHES
        self.barres = ax.barh(
            self.altitudes, np.zeros(self.TRANCHES), height=0.9 / self.TRANCHES, color="#B7C9E8"
        )
        self.axe_z = np.linspace(0, 1, 200)
        (self.loi,) = ax.plot([], [], color=CHAUD)
        (self.echelle,) = ax.plot([], [], color=CHAUD, lw=1.5, ls=":")
        self.nom_H = ax.text(0.015, 0, "$H$", color=CHAUD, fontsize=19, va="bottom")
        (self.mesures,) = ax.plot([], [], "s", color="k", ms=11, label="comptages de Perrin (1909)")
        (self.ajustement,) = ax.plot([], [], "k--", lw=1.5, label="leur ajustement")
        self.valeurs = ax.text(
            0.97, 0.7, "", transform=ax.transAxes, ha="right", va="top", linespacing=1.6,
            fontsize=16,
        )  # fmt: skip
        self.curseur("T", "$T$", 30, 1000, couleur=CHAUD)
        self.curseur("rayon", "$r$", 0.1, 0.5, pas=0.002, puis=self._legender, couleur=CHAUD)
        self.bouton(lambda: "Air" if self.perrin else "Émulsion de Perrin", self.basculer)

    def _habiller(self):
        """Ce qui dépend de la situation : le curseur, les altitudes, les titres."""
        for attribut, slider in self._slider_de.items():
            visible = (attribut == "rayon") == self.perrin
            slider.ax.set_visible(visible)
            slider.set_active(visible)
        facteur, unite = (1e6, "µm") if self.perrin else (1e-3, "km")
        graduations = np.linspace(0, 1, 6)
        altitudes = [f"{g * self.hauteur * facteur:.0f}" for g in graduations]
        self.ax_boite.set_yticks(graduations, altitudes)
        self.ax_boite.set_ylabel(f"altitude $z$ ({unite})", fontsize=17)
        titre = "grains de gomme-gutte dans l'eau, à 20 °C" if self.perrin else "molécules d'air"
        self.ax_boite.set_title(titre, fontsize=17)
        self._legender()

    def _legender(self):
        """Les comptages de Perrin et leur ajustement, au seul rayon où il les a faits."""
        for artiste in (self.mesures, self.ajustement):
            artiste.set_visible(self.comptages)
        masse = "m^*" if self.perrin else "m"  # apparente, poussée d'Archimède déduite
        self.loi.set_label(rf"$\exp(-z/H)$, avec $H=k_BT/{masse}g$")
        traits = [self.loi, *([self.mesures, self.ajustement] if self.comptages else [])]
        self.ax_n.legend(handles=traits, loc="upper right", fontsize=15)

    def dessiner(self):
        H, h = self.H, self.hauteur
        self.points.set_data(self.x, self.z)
        for barre, n in zip(self.barres, self.profil(), strict=True):
            barre.set_width(n)
        self.loi.set_data(np.exp(-self.axe_z * h / H), self.axe_z)
        visible = h > H
        self.echelle.set_data([0, np.exp(-1), np.exp(-1)], [H / h, H / h, 0])
        self.echelle.set_visible(visible)
        self.nom_H.set_visible(visible)
        self.nom_H.set_y(H / h)

        comptages = self.comptages
        if self.perrin:
            lignes = [f"$r$ = {nombre(self.rayon, 3)} µm", f"$H$ = {nombre(H * 1e6, 0)} µm"]
        else:
            lignes = [
                f"$T$ = {nombre(self.T, 0)} K",
                f"$H$ = {nombre(H / 1e3, 1)} km",
                f"$T/T_0$ = {nombre(H / h)}, $T_0 = mgh/k_B$",
            ]
        if comptages:
            z, n = np.array(PERRIN.altitudes), np.array(PERRIN.nombres)
            n0 = np.exp(np.mean(np.log(n)) + np.mean(z) / PERRIN.H)
            self.mesures.set_data(n / n0, z / h)
            self.ajustement.set_data(np.exp(-self.axe_z * h / PERRIN.H), self.axe_z)
            lignes += [
                f"mesuré : $H$ = {nombre(PERRIN.H * 1e6, 0)} µm, d'où",
                rf"$N_A$ = {nombre(PERRIN.avogadro / 1e23, 1)}$\cdot 10^{{23}}$ mol$^{{-1}}$",
            ]
        self.valeurs.set_text("\n".join(lignes))
        return [self.points, *self.barres, self.loi, self.valeurs]


class Fluctuations(Animation):
    """L'énergie de N particules indépendantes : ses fluctuations relatives, en 1/√N.

    À chaque image, l'énergie de chacune des N particules est tirée au hasard selon la loi de
    Boltzmann (à gauche, les 100 premières), et leur moyenne donne une mesure de E/⟨E⟩ (au
    milieu, à une échelle qui ne change jamais). À droite, l'écart type relatif des mesures
    faites à ce N, en échelle log-log ; les points des N déjà étudiés restent, et s'alignent
    sur 1/√N. La touche ``r`` efface tout.

    N : nombre de particules de départ (curseur logarithmique, de 1 à 100 000)
    """

    titre = "Fluctuations de l'énergie"
    MONTREES = 100  # particules dessinées, au plus
    FENETRE = 150  # mesures dessinées, les dernières
    MESURES_MIN = 20  # en deçà, un écart type ne veut rien dire

    def __init__(self, N=10):
        self.log_N = float(np.log10(N))
        self.rng = np.random.default_rng()
        super().__init__(dt=1, intervalle=60)

    # ---------- La physique ----------

    @property
    def N(self):
        return round(10**self.log_N)

    def demarrer(self):
        self.mesures = {}  # pour chaque N étudié, ses mesures de E/⟨E⟩
        self.tirer()

    def tirer(self):
        self.energies = fluctuations.tirer_energies(self.N, self.rng)

    def avancer(self, dt):
        self.tirer()
        self.mesures.setdefault(self.N, []).append(float(self.energies.mean()))

    def ecarts(self):
        """L'écart type relatif mesuré pour chaque N assez étudié : {N: σ_E/⟨E⟩}."""
        return {
            N: fluctuations.ecart_relatif(np.array(serie))
            for N, serie in self.mesures.items()
            if len(serie) >= self.MESURES_MIN
        }

    # ---------- Le dessin ----------

    def initialiser(self, fig):
        fig.set_size_inches(15, 8)
        self.ax_e = ax = fig.add_axes((0.06, 0.19, 0.25, 0.7))
        ax.set(ylim=(0, 6), xticks=[], ylabel="$E_n/k_BT$")
        self.batons = ax.vlines([], [], [], color=CALCULE)
        (self.moyenne,) = ax.plot([0, 1], [1, 1], color=CHAUD, transform=ax.get_yaxis_transform())
        self.ax_m = ax = fig.add_axes((0.375, 0.19, 0.25, 0.7))
        ax.set(xlim=(-self.FENETRE, 3), ylim=(0, 3), xticks=[], xlabel="mesures successives")
        ax.set_title(r"énergie totale $E/\langle E\rangle$")
        self.bande = ax.axhspan(0, 1, color=CHAUD, alpha=0.15, lw=0)
        (self.serie,) = ax.plot([], [], "-", lw=1, marker="o", ms=4, color=CHAUD)
        self.ax_s = ax = fig.add_axes((0.71, 0.19, 0.27, 0.7))
        ax.set(xscale="log", yscale="log", xlim=(0.7, 1.5e5), ylim=(2e-3, 2), xlabel="$N$")
        ax.set_title(r"écart type relatif $\sigma_E/\langle E\rangle$")
        N = np.array([0.7, 1.5e5])
        ax.plot(N, N**-0.5, color=REPERE, lw=1.5, ls="--", label=r"$1/\sqrt{N}$")
        (self.faits,) = ax.plot([], [], "o", color=CALCULE, ms=9, label="mesuré")
        (self.actuel,) = ax.plot([], [], "o", color=CHAUD, ms=13)
        ax.legend(loc="upper right")
        self.valeurs = ax.text(
            0.05, 0.05, "", transform=ax.transAxes, va="bottom", linespacing=1.5, fontsize=15
        )
        self.curseur("log_N", "$N$", 0, 5, pas=0.25, puis=self.tirer, couleur=CHAUD)

    def dessiner(self):
        N = self.N
        montrees = self.energies[: self.MONTREES]
        n = len(montrees)
        self.batons.set_segments([[(i, 0), (i, e)] for i, e in enumerate(montrees)])
        self.batons.set_linewidth(min(40, 150 / n))
        self.ax_e.set_xlim(-0.7, n - 0.3)
        self.moyenne.set_ydata([self.energies.mean()] * 2)
        ecrit = f"{N:,}".replace(",", " ")
        partie = f"{n} des {ecrit} particules" if n < N else f"{ecrit} particule{'s' * (N > 1)}"
        self.ax_e.set_title(partie, fontsize=15)

        serie = np.array(self.mesures.get(N, [])[-self.FENETRE :])
        self.serie.set_data(np.arange(len(serie)) - len(serie) + 1, serie)
        self.bande.set_y(1 - N**-0.5)
        self.bande.set_height(2 * N**-0.5)

        ecarts = self.ecarts()
        mesure = ecarts.pop(N, None)
        self.faits.set_data(list(ecarts), list(ecarts.values()))
        self.actuel.set_data(([], []) if mesure is None else ([N], [mesure]))
        chiffres = 3 if N < 1000 else 4
        self.valeurs.set_text(
            f"$N$ = {ecrit}\n"
            rf"$1/\sqrt{{N}}$ = {nombre(N**-0.5, chiffres)}"
            f"\nmesuré : {'…' if mesure is None else nombre(mesure, chiffres)}"
        )
        return [self.batons, self.moyenne, self.serie, self.bande, self.faits, self.actuel]


class MarcheAleatoire(Trace):
    """Des marches aléatoires tracées l'une après l'autre, et r² en fonction du nombre de pas.

    À droite, r² de chaque marche se trace en même temps qu'elle, de sa couleur : aucune ne
    suit de loi. Les marches finies, la moyenne ⟨r²⟩ sur un grand nombre d'autres se trace à
    son tour, en noir, sur la droite Na².

    marches : les couples (x, y) à tracer, tous de même longueur
    r2_moyen : ⟨r²⟩ après 0, 1, 2… pas, déjà calculé
    nombre_moyen : le nombre de marches de cette moyenne, pour la légende
    a : longueur d'un pas
    ``limites`` et ``pas_par_image`` : ceux de ``Trace``.
    """

    titre = "Marche aléatoire"

    def __init__(self, marches, r2_moyen, nombre_moyen, a=1.0, **habillage):
        super().__init__(marches, **habillage)
        self.a, self.nombre_moyen = a, nombre_moyen
        self.r2 = [x**2 + y**2 for x, y in self.chemins]
        self.r2_moyen = np.asarray(r2_moyen, float)
        self.pas = np.arange(len(self.r2_moyen))

    def demarrer(self):
        super().demarrer()
        self.points_moyenne = 0
        for courbe in getattr(self, "courbes", []):
            courbe.set_data([], [])

    def initialiser(self, fig):
        fig.set_size_inches(15, 8)
        super().initialiser(fig)
        self.ax.set_position((0.06, 0.1, 0.42, 0.84))
        self.ax_r2 = ax = fig.add_axes((0.57, 0.1, 0.41, 0.84))
        droite = self.pas * self.a**2
        haut = 1.05 * max(3 * droite[-1], *(r2.max() for r2 in self.r2))
        ax.set(xlim=(0, self.pas[-1]), ylim=(0, haut), xlabel="nombre de pas $N$", ylabel="$r^2$")
        ax.plot(self.pas, droite, "--", color=CHAUD, lw=2.5, zorder=5, label="$Na^2$")
        self.courbes = [ax.plot([], [], lw=1.5)[0] for _ in self.r2]
        nom = rf"$\langle r^2\rangle$ sur {self.nombre_moyen} marches"
        self.courbes += ax.plot([], [], color="k", lw=3.5, label=nom)
        ax.legend(loc="upper left")

    def avancer(self, dt):
        super().avancer(dt)
        if self.fini and self.points_moyenne < len(self.pas):
            self.points_moyenne += 1
            self.fini = False

    def dessiner(self):
        artistes = super().dessiner()
        n = self.points
        self.courbes[self.chemin].set_data(self.pas[:n], self.r2[self.chemin][:n])
        n = self.points_moyenne
        self.courbes[-1].set_data(self.pas[:n], self.r2_moyen[:n])
        return [*artistes, *self.courbes]


class GazDiatomique(Interactif):
    """La capacité thermique d'un gaz diatomique en fonction de T, seul curseur (log).

    À droite, C_V,m/R entre les paliers 3/2, 5/2 et 7/2, avec les températures Θ_rot et Θ_vib
    du gaz. À gauche, les trois mouvements de la molécule et ce que chacun apporte à C_V,m/R :
    un mouvement gelé est pâle. Les lois sont dans ``animphys.calculs.diatomique``.

    gaz : "H2", "N2" ou "CO"
    temperature : T de départ (K)
    """

    titre = "Gaz diatomique"
    T_MIN, T_MAX = 20.0, 1e4

    def __init__(self, gaz="H2", temperature=300.0):
        self.gaz = GAZ[gaz]
        self.log_T = float(np.log10(temperature))
        super().__init__()

    @property
    def T(self):
        return 10**self.log_T

    def contributions(self):
        """Ce qu'apportent la translation, la rotation et la vibration à C_V,m/R."""
        return 1.5, float(self.gaz.rotation(self.T)[0]), float(self.gaz.vibration(self.T)[0])

    def initialiser(self, fig):
        fig.set_size_inches(15, 8)
        self._mouvements(fig.add_axes((0.02, 0.12, 0.36, 0.84)))
        self.ax = ax = fig.add_axes((0.46, 0.2, 0.52, 0.72))
        ax.set(xscale="log", xlim=(self.T_MIN, self.T_MAX), ylim=(0, 4.6))
        ax.set(xlabel="$T$ (K)", ylabel="$C_{V,m}/R$", yticks=[0, 1.5, 2.5, 3.5])
        ax.set_yticklabels(["0", "3/2", "5/2", "7/2"])
        ax.set_title(self.gaz.formule, fontsize=20)
        for palier in (1.5, 2.5, 3.5):
            ax.axhline(palier, color="0.8", lw=1.2, zorder=0)
        for theta, nom in ((self.gaz.T_rot, "rot"), (self.gaz.T_vib, "vib")):
            if theta > self.T_MIN:
                ax.axvline(theta, color=REPERE, lw=1.5, ls="--")
                arrondi = float(f"{theta:.2g}")
                texte = rf"$\Theta_{{\mathrm{{{nom}}}}}$ = {arrondi:.0f} K"
                ax.text(theta * 0.93, 0.15, texte, color=REPERE, ha="right", rotation=90)
        T = np.geomspace(self.T_MIN, self.T_MAX, 600)
        C, limite = self.gaz.capacite(T), self.gaz.dissociation or np.inf
        stable = limite >= T
        ax.plot(T[stable], C[stable], color=CALCULE)
        if limite < self.T_MAX:  # au-delà, la loi vaut pour la molécule, plus pour le gaz
            ax.plot(T[~stable], C[~stable], color=CALCULE, ls=":")
            ax.text(limite, 3.62, "se dissocie", color=CALCULE, ha="left", fontsize=14)
        self.repere = ax.axvline(self.T, color=CHAUD, lw=1.5)
        (self.point,) = ax.plot([], [], "o", color=CHAUD, ms=13, zorder=5)
        self.valeurs = ax.text(
            0.03, 0.97, "", transform=ax.transAxes, va="top", fontsize=18, linespacing=1.3
        )
        self.valeurs.set_bbox({"color": "white", "pad": 2})
        self.curseur("log_T", "$T$", np.log10(self.T_MIN), np.log10(self.T_MAX), couleur=CHAUD)

    def _mouvements(self, ax):
        """La molécule trois fois, avec les flèches de chaque mouvement."""
        ax.set(xlim=(0, 6), ylim=(0, 9))
        ax.axis("off")
        self.fleches, self.apports = [], []
        for rang, nom in enumerate(("translation", "rotation", "vibration")):
            y = 7.4 - 3 * rang
            x = np.array([1.1, 2.5])
            if nom == "vibration":
                s = np.linspace(0, 1, 200)
                ax.plot(x[0] + 1.4 * s, y + 0.16 * np.sin(14 * np.pi * s), color="0.4", lw=2)
            else:
                ax.plot(x, [y, y], color="0.4", lw=5)
            ax.plot(x, [y, y], "o", color=CALCULE, ms=30, zorder=3)
            self.fleches.append([self._fleche(ax, *f) for f in self._traits(nom, y)])
            ax.text(3.7, y + 0.25, nom, fontsize=19, va="bottom")
            self.apports.append(ax.text(3.7, y - 0.05, "", fontsize=19, va="top", color=CHAUD))

    @staticmethod
    def _traits(nom, y):
        """Les flèches d'un mouvement : (départ, arrivée, courbure, forme)."""
        if nom == "translation":
            return [((1.8, y + 0.2), (1.8, y + 1.2), 0, "-|>")]
        if nom == "rotation":
            return [
                ((2.75, y + 0.45), (1.95, y + 0.95), 0.35, "-|>"),
                ((0.85, y - 0.45), (1.65, y - 0.95), 0.35, "-|>"),
            ]
        return [((x - 0.55, y + 0.7), (x + 0.55, y + 0.7), 0, "<|-|>") for x in (1.1, 2.5)]

    @staticmethod
    def _fleche(ax, depart, arrivee, courbure, forme):
        return ax.add_patch(
            FancyArrowPatch(
                depart, arrivee, connectionstyle=f"arc3,rad={courbure}", arrowstyle=forme,
                mutation_scale=28, lw=3.5, color=CHAUD, zorder=4,
            )
        )  # fmt: skip

    def dessiner(self):
        apports = self.contributions()
        for fleches, texte, apport, plein in zip(
            self.fleches, self.apports, apports, (1.5, 1, 1), strict=True
        ):
            for fleche in fleches:
                fleche.set_alpha(0.08 + 0.92 * min(1, apport / plein))
            gele = "  (gelée)" if apport < 0.05 * plein else ""
            texte.set_text(f"{nombre(apport)}{gele}")
        C = sum(apports)
        self.repere.set_xdata([self.T, self.T])
        self.point.set_data([self.T], [C])
        chiffres = 0 if self.T < 1000 else -1
        ecrit = f"{round(self.T, chiffres):,.0f}".replace(",", " ")
        self.valeurs.set_text(f"$T$ = {ecrit} K\n$C_{{V,m}}$ = {nombre(C)} $R$")

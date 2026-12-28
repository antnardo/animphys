"""
Les ondes : OndeProgressive, OndeStationnaire, PaquetDispersif, Polarisation, EffetPeau,
ReflexionConducteur, GuideOndes, DipoleOscillant et RayonnementCharge.

L'onde progressive et le paquet d'ondes viennent de scripts d'Henri Gonnord (2014).
"""

import numpy as np
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle

from animphys.animation import (
    BLEU,
    GRIS,
    MAGENTA,
    ORANGE,
    VERT,
    Animation,
    _virgules,
    nombre,
)

# Ce qu'une couleur veut dire dans OndeStationnaire, puis dans les ondes électromagnétiques.
INCIDENTE, REFLECHIE, SOMME = BLEU, ORANGE, MAGENTA
CHAMP_E, CHAMP_B = MAGENTA, BLEU

# Les formes d'onde f(x, t), et leur expression pour la légende
FORMES = {
    "gaussienne": (
        lambda k, w, x, t: np.exp(-((k * x - w * t - 1) ** 2) / 2),
        r"$A\, \exp\left(-(kx - \omega t - 1)^2/2\right)$",
    ),
    "sinus": (
        lambda k, w, x, t: np.cos(k * x - w * t),
        r"$A \cos(kx - \omega t)$",
    ),
    "amortie": (
        lambda k, w, x, t: np.cos(k * x - w * t),  # l'amortissement e^{-x/δ} est dans onde()
        r"$A \cos(kx - \omega t)\, e^{-x/\delta}$",
    ),
}


class OndeProgressive(Animation):
    """Une onde progressive f(x - ct), avec des points fixes et un point qui suit l'onde.

    forme : "gaussienne", "sinus" ou "amortie"
    longueur_onde, frequence, amplitude : λ, f et A
    duree : durée de l'animation, en secondes
    attenuation : δ, la longueur d'atténuation de la forme "amortie", réglée au curseur
    """

    titre = "Onde progressive"

    def __init__(
        self,
        forme="gaussienne",
        longueur_onde=1.0,
        frequence=1.0,
        amplitude=1.0,
        duree=6.0,
        attenuation=2.0,
    ):
        self.forme, self.attenuation = forme, attenuation
        self.f, self.legende = FORMES[forme]
        self.lam, self.frequence, self.A = longueur_onde, frequence, amplitude
        self.k = 2 * np.pi / longueur_onde
        self.w = 2 * np.pi * frequence
        super().__init__(dt=0.002, pas_par_image=4, duree=duree)

    def onde(self, x):
        y = self.A * self.f(self.k, self.w, x, self.t)
        if self.forme == "amortie":
            y = y * np.exp(-np.asarray(x) / self.attenuation)
        return y

    def initialiser(self, fig):
        lam, A = self.lam, self.A
        self.x = np.linspace(0, 6 * lam, 300)
        self.x_verts = np.arange(7) * lam  # points fixes, espacés d'une longueur d'onde
        self.x_bleus = (np.arange(6) + 0.5) * lam  # décalés d'une demi-longueur d'onde

        fig.set_size_inches(15, 8)
        bas = 0.2 if self.forme == "amortie" else 0.12
        ax = fig.add_axes((0.06, bas, 0.91, 0.92 - bas))
        for x in (*self.x_verts, *self.x_bleus):
            ax.axvline(x, color=GRIS, lw=1, ls=":", zorder=0)
        ax.axhline(0, color="k", lw=0.8)
        ax.plot([self.x_verts[1]] * 2, [-A, A], "_-", color=VERT, lw=2, ms=16, mew=2)
        ax.plot([self.x_bleus[0]] * 2, [-A, A], "_-", color=ORANGE, lw=2, ms=16, mew=2)
        (self.courbe,) = ax.plot([], [], lw=3.5, color=BLEU)
        (self.verts,) = ax.plot([], [], "o", color=VERT, ms=13, clip_on=False, zorder=4)
        (self.bleus,) = ax.plot([], [], "o", color=ORANGE, ms=13, zorder=4)
        (self.noir,) = ax.plot([], [], "o", color="black", ms=17, zorder=5)
        self.texte = ax.set_title("", loc="right", fontsize=18)
        ax.set_title(self.legende, loc="left", fontsize=20, color=BLEU)

        ax.set_xlabel("$x$")
        ax.set_xticks(self.x_verts, ["$0$", r"$\lambda$"] + [rf"${i}\lambda$" for i in range(2, 7)])
        ax.set_yticks([-A, 0, A], ["$-A$", "$0$", "$A$"])
        ax.tick_params(labelsize=17)
        ax.set(xlim=(self.x[0], self.x[-1]), ylim=(-1.3 * A, 1.3 * A))
        if self.forme == "amortie":
            self.curseur("attenuation", r"$\delta$", 0.3 * lam, 10 * lam, couleur=ORANGE)

    def dessiner(self):
        x_noir = self.w * self.t / self.k  # suit l'onde à la vitesse c = ω / k
        self.courbe.set_data(self.x, self.onde(self.x))
        self.verts.set_data(self.x_verts, self.onde(self.x_verts))
        self.bleus.set_data(self.x_bleus, self.onde(self.x_bleus))
        self.noir.set_data([x_noir], [self.onde(x_noir)])
        temps = f"$t$ = {nombre(self.t * self.frequence, 1)} $T$"
        if self.forme == "amortie":
            temps = f"$\\delta$ = {nombre(self.attenuation / self.lam)} $\\lambda$      {temps}"
        self.texte.set_text(temps)
        return self.courbe, self.verts, self.bleus, self.noir, self.texte


class Polarisation(Animation):
    """Les champs E et B d'une OPPH se propageant selon x dans le vide, en 3D.

    Ey, Ez : amplitudes des composantes de E ; Ez se règle au curseur, entre 0 et Ey
    dephasage : phase de Ez par rapport à Ey (rad), réglée au curseur : 0 ou π rectiligne,
        π/2 circulaire si Ez = Ey, elliptique sinon
    longueur : longueur représentée, en longueurs d'onde
    """

    titre = "Polarisation d'une OPPH"
    bandeau = True

    def __init__(self, Ey=1.0, Ez=1.0, dephasage=0.0, longueur=5.0):
        self.Ey, self.Ez, self.dephasage, self.longueur = Ey, Ez, dephasage, longueur
        super().__init__(dt=0.01)  # t en périodes

    def champs(self, x):
        """(Ey, Ez) et (By, Bz), B en unités de E/c : B = ux ∧ E / c."""
        phase = 2 * np.pi * (self.t - x)
        Ey = self.Ey * np.cos(phase)
        Ez = self.Ez * np.cos(phase + self.dephasage)
        return (Ey, Ez), (-Ez, Ey)

    def initialiser(self, fig):
        self.x = np.linspace(0, self.longueur, 300)
        fig.set_size_inches(15, 8)
        ax = fig.add_axes((0.02, 0.14, 0.96, 0.84), projection="3d")
        ax.set_box_aspect((2.4, 1, 1), zoom=1.25)
        (self.E,) = ax.plot([], [], [], color=CHAMP_E, lw=3, clip_on=False)
        (self.B,) = ax.plot([], [], [], color=CHAMP_B, lw=3, clip_on=False)
        m = max(self.Ey, self.Ez)
        ax.set(xlim3d=(0, self.longueur), ylim3d=(-m, m), zlim3d=(-m, m))
        ax.set(xticks=np.arange(0, self.longueur + 1e-9), yticks=[-m, 0, m], zticks=[-m, 0, m])
        ax.set_xlabel(r"$x/\lambda$", labelpad=18)
        ax.set(ylabel="$y$", zlabel="$z$")
        fig.text(0.03, 0.93, "OPPH dans le vide", fontsize=18)
        fig.text(0.03, 0.87, r"$\vec E$", fontsize=22, color=CHAMP_E)
        fig.text(0.06, 0.87, r"$c\,\vec B$", fontsize=22, color=CHAMP_B)
        self.curseur("dephasage", r"$\varphi$ (rad)", 0, np.pi)
        self.curseur("Ez", "$E_z$", 0, m)

    def dessiner(self):
        champ_E, champ_B = self.champs(self.x)
        self.E.set_data_3d(self.x, *champ_E)
        self.B.set_data_3d(self.x, *champ_B)
        return self.E, self.B


def graduation_demi(n):
    """La graduation n λ/2, simplifiée : 0, λ/2, λ, 3λ/2, 2λ…"""
    if n % 2:
        return r"$\lambda/2$" if n == 1 else rf"${n}\lambda/2$"
    return "$0$" if n == 0 else r"$\lambda$" if n == 2 else rf"${n // 2}\lambda$"


COURBES = (("incidente", "incidente"), ("reflechie", "réfléchie"), ("somme", "somme"))


def boutons_courbes(animation, courbes=COURBES):
    """Un bouton par courbe, qui la montre ou la masque : par défaut l'incidente,
    la réfléchie et la somme.

    ``courbes`` : paires (clé, nom affiché). L'animation garde l'état dans
    ``animation.visibles``, un dictionnaire de booléens à ces clés. À appeler dans
    ``initialiser``.
    """
    for cle, nom in courbes:

        def etiquette(cle=cle, nom=nom):
            return ("☑ " if animation.visibles[cle] else "☐ ") + nom

        def basculer(cle=cle):
            animation.visibles[cle] = not animation.visibles[cle]

        animation.bouton(etiquette, basculer)


class OndeStationnaire(Animation):
    """Une onde progressive réfléchie en x = 0 : la somme des deux est une onde stationnaire.

    L'incidente A cos(ωt + kx) va vers les x décroissants, la réfléchie -rA cos(ωt - kx)
    repart. Pour r = 1, leur somme -2A sin(ωt) sin(kx) vibre sur place, entre l'enveloppe
    ±2A |sin kx| : nœuds en x = nλ/2, ventres à mi-chemin. Pour r < 1, les nœuds ne
    sont plus immobiles (onde stationnaire partielle).

    En haut, l'incidente et la réfléchie, qui se déplacent ; en bas, leur somme et son
    enveloppe, d'amplitude (1 + r)A aux ventres et (1 - r)A aux nœuds, que marquent les
    traits pointillés.

    longueur_onde, frequence, amplitude : λ, f et A
    reflexion : r, le rapport des amplitudes réfléchie et incidente, réglé au curseur
    longueur : longueur représentée, en longueurs d'onde
    composantes : dessiner aussi l'incidente et la réfléchie au départ ; trois boutons
        montrent ou masquent chaque courbe, la touche c les deux composantes à la fois
    """

    titre = "Onde stationnaire"
    bandeau = True

    def __init__(
        self,
        longueur_onde=1.0,
        frequence=1.0,
        amplitude=1.0,
        reflexion=1.0,
        longueur=2.5,
        composantes=True,
    ):
        self.lam, self.frequence, self.A = longueur_onde, frequence, amplitude
        self.reflexion, self.longueur = reflexion, longueur
        self.visibles = {"incidente": composantes, "reflechie": composantes, "somme": True}
        self.k = 2 * np.pi / longueur_onde
        self.w = 2 * np.pi * frequence
        super().__init__(dt=0.002 / frequence, pas_par_image=4)

    def ondes(self, x):
        """(incidente, réfléchie, somme) en x, à l'instant self.t."""
        incidente = self.A * np.cos(self.w * self.t + self.k * x)
        reflechie = -self.reflexion * self.A * np.cos(self.w * self.t - self.k * x)
        return incidente, reflechie, incidente + reflechie

    def enveloppe(self, x):
        """L'amplitude de la somme en x : A |1 - r e^{2ikx}|."""
        return self.A * np.abs(1 - self.reflexion * np.exp(2j * self.k * x))

    def initialiser(self, fig):
        lam, A = self.lam, self.A
        self.x = np.linspace(0, self.longueur * lam, 400)
        self.x_noeuds = np.arange(0, self.longueur + 1e-9, 0.5) * lam
        self.x_ventres = self.x_noeuds[:-1] + lam / 4

        fig.set_size_inches(15, 8)
        haut = fig.add_axes((0.06, 0.65, 0.91, 0.28))
        bas = fig.add_axes((0.06, 0.18, 0.91, 0.4), sharex=haut)
        for ax, borne in ((haut, 1), (bas, 2)):
            ax.axvspan(-lam, 0, color="0.6", lw=0)  # la paroi, où l'onde se réfléchit
            ax.axhline(0, color="k", lw=0.8)
            for x in self.x_noeuds:
                ax.axvline(x, color="0.35", lw=1.2, ls=":")
            ax.set_ylim(-1.15 * borne * A, 1.15 * borne * A)
            crans = range(-borne, borne + 1)
            noms = {-2: "$-2A$", -1: "$-A$", 0: "$0$", 1: "$A$", 2: "$2A$"}
            ax.set_yticks([n * A for n in crans], [noms[n] for n in crans])
        haut.tick_params(labelbottom=False)
        demis = range(int(2 * self.longueur) + 1)
        bas.set_xticks([n * lam / 2 for n in demis], [graduation_demi(n) for n in demis])
        bas.set(xlim=(-0.08 * lam, self.x[-1]), xlabel="$x$")

        (self.incidente,) = haut.plot([], [], color=INCIDENTE)
        (self.reflechie,) = haut.plot([], [], color=REFLECHIE)
        haut.set_title("← incidente", loc="left", color=INCIDENTE, fontsize=18)
        self.nom_reflechie = haut.set_title("", loc="right", color=REFLECHIE, fontsize=18)
        self.horloge(haut, r"$t = {t:.2f}$ s", position=(0.5, 1.05)).set_ha("center")
        (self.env_haut,) = bas.plot([], [], "--", lw=1.5, color="0.35")
        (self.env_bas,) = bas.plot([], [], "--", lw=1.5, color="0.35")
        (self.somme,) = bas.plot([], [], lw=3.5, color=SOMME)
        (self.noeuds,) = bas.plot([], [], "o", color="k", ms=11, zorder=5, clip_on=False)
        (self.ventres,) = bas.plot([], [], "o", color=SOMME, ms=11, zorder=5)
        self.verdict = bas.set_title("", loc="left", color=SOMME, fontsize=18)
        self.amplitudes = bas.set_title("", loc="right", fontsize=17, color=SOMME)
        self.curseur("reflexion", "$r$", 0, 1, couleur=REFLECHIE)
        boutons_courbes(self)

    def touche(self, cle):
        if cle == "c":
            composantes = not (self.visibles["incidente"] or self.visibles["reflechie"])
            self.visibles["incidente"] = self.visibles["reflechie"] = composantes
            return True
        return False

    def dessiner(self):
        courbes = (self.incidente, self.reflechie, self.somme)
        for (cle, _), ligne, y in zip(COURBES, courbes, self.ondes(self.x), strict=True):
            ligne.set_data(*((self.x, y) if self.visibles[cle] else ([], [])))
        enveloppe = self.enveloppe(self.x)
        self.env_haut.set_data(self.x, enveloppe)
        self.env_bas.set_data(self.x, -enveloppe)
        self.noeuds.set_data(self.x_noeuds, self.ondes(self.x_noeuds)[2])
        self.ventres.set_data(self.x_ventres, self.ondes(self.x_ventres)[2])
        r = self.reflexion
        nature = {0: "onde progressive", 1: "onde stationnaire"}
        self.verdict.set_text("somme : " + nature.get(r, "onde stationnaire partielle"))
        self.nom_reflechie.set_text(f"$r$ = {nombre(r)}   réfléchie →")
        self.amplitudes.set_text(
            f"ventres : $(1+r)A$ = {nombre(1 + r)} $A$      nœuds : $(1-r)A$ = {nombre(1 - r)} $A$"
        )
        artistes = (self.incidente, self.reflechie, self.somme, self.env_haut, self.env_bas)
        return (*artistes, self.noeuds, self.ventres)


# ---------- Paquet d'ondes dans un milieu dispersif ----------

# Les relations de dispersion en unités réduites : K = k / k̄ et Ω = ω / ω̄, où k̄ et ω̄
# sont ceux de la porteuse, donc Ω(1) = 1. r = ωc / (c k̄) pour une relation à coupure.
# Chacune : (Ω(K, r), son expression pour le titre).
RELATIONS = {
    "non dispersif": (lambda K, r: K, r"$\omega = c\,k$ : non dispersif"),
    "plasma": (
        lambda K, r: np.sqrt((r**2 + K**2) / (r**2 + 1)),
        r"$\omega^2 = \omega_p^2 + c^2k^2$ : plasma",
    ),
    "klein-gordon": (
        lambda K, r: np.sqrt((r**2 + K**2) / (r**2 + 1)),
        r"$\omega^2 = \omega_c^2 + c^2k^2$ : Klein-Gordon",
    ),
    "gravite": (lambda K, r: np.sqrt(K), r"$\omega = \sqrt{g\,k}$ : houle en eau profonde"),
    "capillarite": (
        lambda K, r: K**1.5,
        r"$\omega = \sqrt{\gamma k^3/\rho}$ : ondes capillaires",
    ),
    "schrodinger": (
        lambda K, r: K**2,
        r"$\omega = \hbar k^2/2m$ : particule libre",
    ),
}


class PaquetDispersif(Animation):
    """Un paquet d'ondes gaussien, somme d'ondes planes, dans un milieu dispersif.

    Le paquet est la somme de ``composantes`` ondes cos(kx - ω(k)t) de vecteurs d'onde
    répartis autour de k̄, d'amplitudes gaussiennes. Un point noir suit une crête de la
    porteuse, à la vitesse de phase ω̄/k̄ ; un triangle magenta suit le sommet de l'enveloppe,
    à la vitesse de groupe dω/dk en k̄. À gauche, la relation de dispersion : la pente
    de la corde est v_φ, celle de la tangente v_g.

    Unités : la longueur d'onde λ̄ et la période T̄ de la porteuse, donc v_φ = 1.

    dispersion : "non dispersif", "plasma", "klein-gordon", "gravite", "capillarite"
        ou "schrodinger"
    largeur : largeur spectrale Δk / k̄ (écart type)
    coupure : ωc / (c k̄), pour "plasma" et "klein-gordon"
    duree : durée de l'animation, en T̄
    composantes : nombre d'ondes planes sommées
    """

    titre = "Paquet d'ondes dispersif"

    def __init__(self, dispersion="plasma", largeur=0.08, coupure=1.0, duree=30.0, composantes=241):
        if dispersion not in RELATIONS:
            raise ValueError(f"dispersion : une de {', '.join(RELATIONS)}")
        self.relation, self.legende = RELATIONS[dispersion]
        self.largeur, self.coupure, self.composantes = largeur, coupure, composantes
        h = 1e-5
        self.vg = (self.Omega(1 + h) - self.Omega(1 - h)) / (2 * h)  # en unités de v_φ
        super().__init__(dt=0.02, pas_par_image=2, duree=duree)

    def Omega(self, K):
        """La relation de dispersion réduite ω/ω̄ en fonction de k/k̄."""
        return self.relation(K, self.coupure)

    def preparer(self):
        """Les ondes planes du paquet : vecteurs d'onde, pulsations, amplitudes."""
        K = 1 + self.largeur * np.linspace(-4, 4, self.composantes)
        self.k = 2 * np.pi * K
        self.w = 2 * np.pi * self.Omega(K)
        amplitudes = np.exp(-((K - 1) ** 2) / (2 * self.largeur**2))
        self.a = amplitudes / amplitudes.sum()  # ψ(0, 0) = 1
        self.saut = max(1, round(1.5 / (2 * np.pi * self.largeur)))  # 1,5 demi-largeur

    def psi(self, x, t=None):
        """L'onde complexe Σ a exp(i(kx - ωt)) ; le paquet est sa partie réelle."""
        t = self.t if t is None else t
        x = np.atleast_1d(np.asarray(x, float))
        return np.exp(1j * (np.outer(x, self.k) - self.w * t)) @ self.a

    def positions(self):
        """(crête suivie, sommet de l'enveloppe) à l'instant t.

        La crête avance à v_φ = 1. Quand elle s'écarte du sommet de plus de ``self.saut``
        longueurs d'onde (un nombre entier), on suit la crête qui se trouve à la même
        distance de l'autre côté : le point noir traverse le paquet, encore et encore.
        """
        x_groupe = self.vg * self.t
        x_phase = x_groupe + (self.t - x_groupe + self.saut) % (2 * self.saut) - self.saut
        return x_phase, x_groupe

    def demarrer(self):
        self.preparer()

    def initialiser(self, fig):
        etalement = 1 / (2 * np.pi * self.largeur)  # demi-largeur du paquet, en λ̄
        xmin = -5 * etalement
        xmax = max(1.0, self.vg) * self.duree + 5 * etalement
        self.x = np.linspace(xmin, xmax, min(4000, int(30 * (xmax - xmin))))
        fig.set_size_inches(15, 8)
        relation = fig.add_axes((0.06, 0.2, 0.25, 0.72))
        ax = fig.add_axes((0.42, 0.2, 0.55, 0.72))

        # à gauche, la relation de dispersion, la corde (v_φ) et la tangente (v_g)
        K = np.linspace(0.01, 2, 200)
        relation.plot(K, self.Omega(K), color=BLEU, lw=3.5)
        # le spectre, ±2Δk autour de k̄ ; il suit le curseur (voir dessiner)
        self.spectre = relation.axvspan(0, 1, color=ORANGE, alpha=0.3, lw=0)
        relation.plot([0, 2], [0, 2], "--", color="black", lw=2)
        relation.plot(K, 1 + self.vg * (K - 1), "--", color=MAGENTA, lw=2)
        relation.plot([1], [1], "o", color="black", ms=11)
        relation.set(xlim=(0, 2), ylim=(0, 1.05 * max(2.0, float(self.Omega(2.0)))))
        relation.set(xlabel=r"$k/\bar k$", ylabel=r"$\omega/\bar\omega$", xticks=[0, 1, 2])
        relation.locator_params(axis="y", integer=True)
        relation.set_title("relation de dispersion", color=BLEU)
        # le nom de chaque pente, au bout de sa droite
        ecart = 0.0 if abs(self.vg - 1) > 0.15 else 0.12
        relation.text(2.05, 2 + ecart, r"pente $v_\varphi$", va="center")
        relation.text(2.05, 1 + self.vg - ecart, "pente $v_g$", va="center", color=MAGENTA)

        # à droite, le paquet, son enveloppe et les deux points
        (self.courbe,) = ax.plot([], [], color=BLEU, lw=2)
        (self.haut,) = ax.plot([], [], "--", color=GRIS, lw=1.5)
        (self.bas,) = ax.plot([], [], "--", color=GRIS, lw=1.5)
        (self.crete,) = ax.plot(
            [], [], "o", color="black", ms=14, zorder=3, label=r"une crête : $v_\varphi$"
        )
        (self.sommet,) = ax.plot(
            [],
            [],
            "v",
            color=MAGENTA,
            ms=14,
            label=rf"l'enveloppe : $v_g$ = {nombre(self.vg)} $v_\varphi$",
        )
        ax.axhline(0, color="k", lw=0.8)
        ax.set(xlim=(xmin, xmax), ylim=(-1.2, 1.6), xlabel=r"$x/\bar\lambda$", yticks=[0])
        ax.set_title(self.legende, fontsize=18)
        ax.legend(loc="upper right", fontsize=16)
        self.horloge(ax, r"$t = {t:.1f}\,\bar T$", position=(0.02, 0.92))
        self.valeur = ax.text(0.02, 0.05, "", transform=ax.transAxes, color=ORANGE, fontsize=17)
        self.curseur("largeur", r"$\Delta k/\bar k$", 0.02, 0.2, puis=self.preparer, couleur=ORANGE)

    def dessiner(self):
        valeur = self.psi(self.x)
        x_phase, x_groupe = self.positions()
        self.courbe.set_data(self.x, valeur.real)
        self.haut.set_data(self.x, np.abs(valeur))
        self.bas.set_data(self.x, -np.abs(valeur))
        self.crete.set_data([x_phase], self.psi(x_phase).real)
        self.sommet.set_data([x_groupe], np.abs(self.psi(x_groupe)) + 0.12)
        self.spectre.set_x(1 - 2 * self.largeur)
        self.spectre.set_width(4 * self.largeur)
        self.valeur.set_text(rf"$\Delta k$ = {nombre(self.largeur)} $\bar k$")
        return self.courbe, self.haut, self.bas, self.crete, self.sommet, self.spectre, self.valeur


# ---------- Rayonnement d'une charge accélérée ----------

MOUVEMENTS = ("lineaire", "circulaire", "souris")


class RayonnementCharge(Animation):
    """Le champ électrique rayonné par une charge accélérée, dans le plan de son mouvement.

    C'est le champ d'accélération non relativiste (v ≪ c), pris à l'instant retardé t'
    tel que c (t - t') = |r - r_q(t')| :

        E(r, t) = -q a⊥(t') / (4π ε0 c² |r - r_q(t')|),

    a⊥ étant la composante de l'accélération perpendiculaire à la direction
    d'observation. Les flèches donnent la direction de E, leur noirceur sa norme.

    Unités : c = 1, la longueur d'onde λ = 2πc/ω, la période T = 2π/ω, q/(4π ε0 c²) = 1.

    mouvement : "lineaire" (oscillation selon y), "circulaire" ou "souris" (la charge
        suit le pointeur, rappelée par un ressort amorti au critique, ce qui borne sa
        vitesse à c/2 ; elle est au repos à l'origine au départ)
    amplitude : amplitude des mouvements linéaire et circulaire, en λ
    taille : demi-côté de la figure, en λ
    points : flèches par côté
    echelle : longueur des flèches en fonction de la norme de E, entre ``longueur_min`` et
        la maille de la grille — "constante" (longueur fixe, seule la noirceur porte la
        norme), "puissance" ((|E|/E_ref)^0,4), "log" (log(1 + |E|/E_ref)) ou "tanh"
        (tanh(|E|/E_ref)). E_ref est fixe, |E| à 1 λ pour l'accélération maximale
        du mouvement circulaire : l'échelle ne change pas d'une image à l'autre.

    Touches 1, 2 et 3 : mouvement linéaire, circulaire, à la souris.
    """

    ECHELLES = ("constante", "puissance", "log", "tanh")
    longueur_min = 0.25  # longueur de la plus petite flèche, en part de la maille

    titre = "Rayonnement d'une charge accélérée"
    blit = True  # 1 000 flèches : redessiner axes et graduations à chaque image coûte plus cher

    def __init__(
        self, mouvement="lineaire", amplitude=0.05, taille=2.5, points=31, echelle="puissance"
    ):
        if mouvement not in MOUVEMENTS:
            raise ValueError(f"mouvement : un de {', '.join(MOUVEMENTS)}")
        if echelle not in self.ECHELLES:
            raise ValueError(f"echelle : une de {', '.join(self.ECHELLES)}")
        self.echelle = echelle
        self.mouvement, self.A, self.taille, self.points = mouvement, amplitude, taille, points
        self.rayon_souris = 6 * amplitude  # la charge reste dans ce disque
        self.w0 = 1.3 / self.rayon_souris  # vitesse au plus 0,37 w0 × rayon ≈ c/2
        self.duree_memoire = np.sqrt(2) * taille + 2 * self.rayon_souris + 0.5
        super().__init__(dt=0.01, pas_par_image=2)

    # ---------- La physique ----------

    def demarrer(self):
        self.position = np.zeros(2)
        self.vitesse = np.zeros(2)
        self.cible = np.zeros(2)
        self.memoire_t = [0.0]  # le passé de la charge, pour le mouvement à la souris
        self.memoire_r = [np.zeros(2)]
        self.memoire_a = [np.zeros(2)]
        self._passe = None

    def acceleration_souris(self):
        """Le rappel vers le pointeur, amorti au critique."""
        return self.w0**2 * (self.cible - self.position) - 2 * self.w0 * self.vitesse

    def avancer(self, dt):
        if self.mouvement != "souris":
            return
        self.vitesse = self.vitesse + self.acceleration_souris() * dt
        self.position = self.position + self.vitesse * dt
        self.memoire_t.append(self.t + dt)
        self.memoire_r.append(self.position.copy())
        self.memoire_a.append(self.acceleration_souris())
        self._passe = None
        if self.memoire_t[-1] - self.memoire_t[0] > self.duree_memoire:
            del self.memoire_t[0], self.memoire_r[0], self.memoire_a[0]

    def charge(self, t):
        """Position et accélération de la charge aux instants t (tableaux (2, …))."""
        t = np.asarray(t, float)
        w = 2 * np.pi
        if self.mouvement == "lineaire":
            r = np.array([np.zeros_like(t), self.A * np.sin(w * t)])
            return r, -(w**2) * r
        if self.mouvement == "circulaire":
            r = self.A * np.array([np.cos(w * t), np.sin(w * t)])
            return r, -(w**2) * r
        if self._passe is None:  # le passé de la charge, converti une fois par pas
            self._passe = (
                np.array(self.memoire_t),
                np.array(self.memoire_r).T,
                np.array(self.memoire_a).T,
            )
        temps, r, a = self._passe
        position = np.array([np.interp(t, temps, r[0]), np.interp(t, temps, r[1])])
        acceleration = np.array([np.interp(t, temps, a[0]), np.interp(t, temps, a[1])])
        return position, acceleration

    def retarde(self, X, Y, t=None, iterations=20):
        """L'instant retardé t' de chaque point (X, Y), par points fixes.

        t' = t - |r - r_q(t')| converge, l'erreur étant multipliée par v/c à chaque tour.
        """
        t = self.t if t is None else t
        t_ret = t - np.hypot(X, Y)
        for _ in range(iterations):
            (xq, yq), _ = self.charge(t_ret)
            t_ret = t - np.hypot(X - xq, Y - yq)
        return t_ret

    def champ(self, X, Y, t=None):
        """(Ex, Ey) rayonné aux points (X, Y), à l'instant t."""
        t_ret = self.retarde(X, Y, t)
        (xq, yq), (ax, ay) = self.charge(t_ret)
        dx, dy = X - xq, Y - yq
        distance = np.hypot(dx, dy)
        distance = np.where(distance == 0, np.inf, distance)  # sur la charge : pas de champ
        nx, ny = dx / distance, dy / distance
        projection = ax * nx + ay * ny  # a·n
        return -(ax - projection * nx) / distance, -(ay - projection * ny) / distance

    def position_actuelle(self):
        if self.mouvement == "souris":
            return self.position
        r, _ = self.charge(self.t)
        return r

    # ---------- La mise en scène ----------

    def initialiser(self, fig):
        self.ax = ax = fig.add_subplot()
        cote = np.linspace(-self.taille, self.taille, self.points)
        self.X, self.Y = np.meshgrid(cote, cote)
        self.pres = np.hypot(self.X, self.Y) < max(2 * self.A, 0.15)  # trop près : caché
        pas = cote[1] - cote[0]
        zero = np.zeros_like(self.X)
        reference = (2 * np.pi) ** 2 * self.A  # |E| d'une accélération maximale, à 1 λ
        self.fleches = ax.quiver(
            self.X,
            self.Y,
            zero,
            zero,
            zero,
            cmap="Greys",
            norm=Normalize(0, reference),
            pivot="middle",
            angles="xy",
            scale_units="xy",
            scale=1 / (0.8 * pas),
            width=0.004,
        )
        # Les flèches du bord sont rognées à l'intérieur du cadre : redessinées à chaque image
        # par-dessus un fond qui contient le cadre (voir ``blit``), elles le barreraient.
        interieur = Rectangle((0.006, 0.006), 0.988, 0.988, transform=ax.transAxes)
        self.fleches.set_clip_path(interieur)
        (self.trajectoire,) = ax.plot([], [], color="tab:blue", lw=1)
        (self.point,) = ax.plot([], [], "o", color="tab:red", ms=10)
        ax.set(xlim=(-self.taille, self.taille), ylim=(-self.taille, self.taille))
        ax.set(xlabel=r"$x/\lambda$", ylabel=r"$y/\lambda$", aspect="equal")
        self.nom = ax.set_title("")
        fig.text(0.02, 0.02, "1 : linéaire   2 : circulaire   3 : à la souris", fontsize=12)
        self.horloge(ax, "$t = {t:.2f}\\,T$", position=(0.02, 0.95))
        fig.canvas.mpl_connect("motion_notify_event", self.suivre)
        self.decor()

    def decor(self):
        """Le titre et la trajectoire du mouvement en cours."""
        theta = np.linspace(0, 2 * np.pi, 100)
        if self.mouvement == "lineaire":
            self.trajectoire.set_data([0, 0], [-self.A, self.A])
            titre = "Charge en oscillation rectiligne"
        elif self.mouvement == "circulaire":
            self.trajectoire.set_data(self.A * np.cos(theta), self.A * np.sin(theta))
            titre = "Charge en mouvement circulaire"
        else:
            r = self.rayon_souris
            self.trajectoire.set_data(r * np.cos(theta), r * np.sin(theta))
            titre = "Charge menée par la souris"
        self.nom.set_text(titre)

    def suivre(self, event):
        """Le pointeur fixe la cible du mouvement à la souris, ramenée dans le disque."""
        if event.inaxes is not self.ax or event.xdata is None:
            return
        cible = np.array([event.xdata, event.ydata])
        distance = np.hypot(*cible)
        if distance > self.rayon_souris:
            cible *= self.rayon_souris / distance
        self.cible = cible

    def touche(self, cle):
        if cle not in ("1", "2", "3"):
            return False
        self.mouvement = MOUVEMENTS[int(cle) - 1]
        self.recommencer()
        self.decor()
        return True

    def longueur(self, norme):
        """Longueur des flèches (1 = la maille) pour des champs de norme ``norme``."""
        x = norme / (2 * np.pi) ** 2 / self.A  # |E| / E_ref
        if self.echelle == "constante":
            return np.ones_like(x)
        f = {"puissance": lambda x: x**0.4, "log": np.log1p, "tanh": np.tanh}[self.echelle]
        return np.clip(f(x), self.longueur_min, 1.0)

    def dessiner(self):
        Ex, Ey = self.champ(self.X, self.Y)
        norme = np.hypot(Ex, Ey)
        longueur = self.longueur(norme) / np.where(norme == 0, 1, norme)
        U = np.where(self.pres | (norme == 0), 0, Ex * longueur)
        V = np.where(self.pres | (norme == 0), 0, Ey * longueur)
        self.fleches.set_UVC(U, V, np.where(self.pres, 0, norme))
        self.point.set_data(*([c] for c in self.position_actuelle()))
        return self.fleches, self.trajectoire, self.point, self.nom


class DipoleOscillant(Animation):
    """Les lignes de champ électrique d'un dipôle oscillant, champ exact (Hertz, 1889).

    Le dipôle p(t) = p0 cos(ωt) u_z est en O. Le champ E est de divergence nulle et de
    révolution autour de Oz : ses lignes, dans un plan méridien, sont les lignes de
    niveau de la fonction de courant

        Ψ(r, θ, t) = sin²θ [p(t') / r + ṗ(t') / c],   t' = t - r/c,

    telle que E_r = ∂Ψ/∂θ / (r² sinθ) et E_θ = -∂Ψ/∂r / (r sinθ), au facteur
    1/(4π ε0) près. Près du dipôle, le terme en p/r domine : les lignes sont celles du
    dipôle statique, qui suivent p(t) ; au-delà de r ≈ λ, le terme en ṗ/c l'emporte :
    les lignes se referment sur elles-mêmes, se détachent et partent à c.

    Unités : c = 1, la longueur d'onde λ = 2πc/ω, la période T = 2π/ω, p0/(4π ε0) = 1.

    taille : demi-côté de la figure, en λ
    lignes : nombre de lignes de niveau de chaque signe
    zones : tracer le cercle r = λ/2π, où les deux termes de Ψ sont égaux
    points : résolution de la grille, par côté
    """

    titre = "Lignes de champ d'un dipôle oscillant"

    def __init__(self, taille=1.5, lignes=7, zones=True, points=401):
        self.taille, self.lignes, self.zones, self.points = taille, lignes, zones, points
        super().__init__(dt=0.005, pas_par_image=2)

    # ---------- La physique ----------

    def courant(self, X, Z, t=None):
        """La fonction de courant Ψ aux points (X, Z) du plan méridien, à l'instant t."""
        t = self.t if t is None else t
        w = 2 * np.pi
        r = np.hypot(X, Z)
        r = np.where(r == 0, 1.0, r)  # en O, Ψ diverge : la valeur est masquée au dessin
        sin2 = (X / r) ** 2
        t_ret = t - r
        return sin2 * (np.cos(w * t_ret) / r - w * np.sin(w * t_ret))

    @staticmethod
    def champ(X, Z, t):
        """(E_x, E_z) exact aux points (X, Z), à l'instant t."""
        w = 2 * np.pi
        r = np.hypot(X, Z)
        cos, sin = Z / r, X / r
        t_ret = t - r
        p = np.cos(w * t_ret)
        dp = -w * np.sin(w * t_ret)
        d2p = -(w**2) * p
        Er = 2 * cos / r**3 * (p + r * dp)
        Et = sin / r**3 * (p + r * dp + r**2 * d2p)
        return Er * sin + Et * cos, Er * cos - Et * sin

    # ---------- La mise en scène ----------

    def initialiser(self, fig):
        self.ax = ax = fig.add_subplot()
        cote = np.linspace(-self.taille, self.taille, self.points)
        self.X, self.Z = np.meshgrid(cote, cote)
        self.pres = np.hypot(self.X, self.Z) < 0.06  # Ψ y diverge : caché
        haut = 2 * np.pi  # amplitude de Ψ en zone de rayonnement, dans le plan θ = π/2
        pas = haut / (self.lignes + 0.5)
        self.niveaux = np.concatenate(
            [-pas * np.arange(self.lignes, 0, -1), pas * np.arange(1, self.lignes + 1)]
        )
        self.contours = None
        if self.zones:
            theta = np.linspace(0, 2 * np.pi, 200)
            rz = 1 / (2 * np.pi)
            nom = r"$r = \lambda/2\pi$"
            ax.plot(rz * np.cos(theta), rz * np.sin(theta), "--", color="0.5", lw=1, label=nom)
            ax.legend(loc="upper left", bbox_to_anchor=(1.02, 0.92), frameon=False)
        (self.fleche,) = ax.plot([], [], color="black", lw=4, solid_capstyle="butt")
        ax.set(xlim=(-self.taille, self.taille), ylim=(-self.taille, self.taille))
        ax.set(xlabel=r"$x/\lambda$", ylabel=r"$z/\lambda$", aspect="equal")
        ax.set_title(r"Dipôle $p_0\cos(\omega t)\,\vec u_z$ : lignes de $\vec E$")
        self.horloge(ax, "$t = {t:.2f}\\,T$", position=(1.04, 0.95))  # hors des lignes

    def dessiner(self):
        if self.contours is not None:
            self.contours.remove()
        psi = np.ma.masked_where(self.pres, self.courant(self.X, self.Z))
        couleurs = ["tab:blue" if n < 0 else "tab:red" for n in self.niveaux]
        self.contours = self.ax.contour(
            self.X,
            self.Z,
            psi,
            levels=self.niveaux,
            colors=couleurs,
            linewidths=1.2,
            linestyles="solid",
        )
        longueur = 0.05 * np.cos(2 * np.pi * self.t)
        self.fleche.set_data([0, 0], [-longueur, longueur])
        return [self.contours, self.fleche]

    def instantane(self, t, fichier):
        """Enregistre la figure à l'instant t (en périodes), sans l'afficher."""
        if self.fig is None:
            self.run(montrer=False)
        self.t = t
        self._dessin()
        self.fig.savefig(fichier, bbox_inches="tight")


# ---------- Ondes dans les conducteurs ----------

MU0 = 4e-7 * np.pi  # perméabilité du vide, H/m


class EffetPeau(Animation):
    """L'onde atténuée dans un conducteur ohmique, et son épaisseur de peau.

    Dans le conducteur (z > 0), E = E0 exp(-z/δ) cos(ωt - z/δ) u_x, avec
    δ = √(2 / (μ0 γ ω)) ; B est en retard de π/4 et d'amplitude √2 E0 / (δω), dessiné
    à sa propre échelle. La densité de courant j = γE a l'allure de E. Le curseur règle
    la fréquence : δ diminue comme 1/√f.

    conductivite : γ, en S/m (cuivre : 6e7)
    frequence : f, en Hz, réglée au curseur entre 100 kHz et 10 GHz
    profondeur : profondeur représentée, en m
    Le temps est compté en périodes : l'animation ne ralentit pas quand f augmente.
    """

    titre = "Effet de peau"
    bandeau = True

    def __init__(self, conductivite=6e7, frequence=1e7, profondeur=100e-6):
        self.gamma, self.profondeur = conductivite, profondeur
        self.log_f = np.log10(frequence)
        self.visibles = {"E": True, "B": True, "enveloppe": True}
        super().__init__(dt=0.005, pas_par_image=2)

    @property
    def frequence(self):
        return 10**self.log_f

    def epaisseur(self, frequence=None):
        """δ = √(2 / (μ0 γ ω)), en m."""
        f = self.frequence if frequence is None else frequence
        return np.sqrt(2 / (MU0 * self.gamma * 2 * np.pi * f))

    def champs(self, z, t=None):
        """(E/E0, B/Bmax) aux profondeurs z (m), t étant compté en périodes."""
        t = self.t if t is None else t
        u = z / self.epaisseur()
        phase = 2 * np.pi * t - u
        return np.exp(-u) * np.cos(phase), np.exp(-u) * np.cos(phase - np.pi / 4)

    def initialiser(self, fig):
        fig.set_size_inches(15, 8)
        self.ax = ax = fig.add_axes((0.07, 0.2, 0.9, 0.72))
        self.z = np.linspace(0, self.profondeur, 500)
        micro = self.z * 1e6
        self.micro = micro
        ax.axvspan(0, micro[-1], color="0.93", lw=0)
        (self.env_haut,) = ax.plot([], [], "--", lw=1.5, color=GRIS)
        (self.env_bas,) = ax.plot([], [], "--", lw=1.5, color=GRIS)
        (self.courbe_E,) = ax.plot([], [], color=CHAMP_E, lw=3.5)
        (self.courbe_B,) = ax.plot([], [], color=CHAMP_B, lw=2.5)
        self.trait = ax.axvline(0, color=ORANGE, lw=2, ls=":")
        self.nom = ax.text(0, 1.05, r"$\delta$", ha="center", color=ORANGE, fontsize=20)
        self.info = ax.set_title("", loc="right", color=ORANGE, fontsize=18)
        ax.set_title(r"$E_x$ (et $j_x=\gamma E_x$)", loc="left", color=CHAMP_E, fontsize=18)
        ax.text(
            0.2, 1.02, r"$B_y$, à son échelle", transform=ax.transAxes, color=CHAMP_B, fontsize=18
        )
        ax.text(0.98, 0.04, r"tirets : $\pm E_0\,e^{-z/\delta}$", transform=ax.transAxes,
                ha="right", color=GRIS, fontsize=16)  # fmt: skip
        ax.axhline(0, color="black", lw=0.8)
        ax.set(xlim=(-0.03 * micro[-1], micro[-1]), ylim=(-1.2, 1.2), yticks=[-1, 0, 1])
        ax.set(xlabel=r"profondeur $z$ (µm)", ylabel=r"$E/E_0$")
        self.horloge(ax, "$t = {t:.2f}\\,T$", position=(0.02, 0.93))
        self.curseur("log_f", "$f$", 5, 10, couleur=ORANGE)
        boutons_courbes(self, (("E", "E (et j)"), ("B", "B"), ("enveloppe", "enveloppe")))

    def dessiner(self):
        E, B = self.champs(self.z)
        delta = self.epaisseur()
        enveloppe = np.exp(-self.z / delta)
        vide = ([], [])
        montrer = self.visibles
        self.env_haut.set_data(*((self.micro, enveloppe) if montrer["enveloppe"] else vide))
        self.env_bas.set_data(*((self.micro, -enveloppe) if montrer["enveloppe"] else vide))
        self.courbe_E.set_data(*((self.micro, E) if montrer["E"] else vide))
        self.courbe_B.set_data(*((self.micro, B) if montrer["B"] else vide))
        self.trait.set_xdata([delta * 1e6] * 2)
        self.nom.set_x(delta * 1e6)
        self.info.set_text(
            f"$f$ = {formater_frequence(self.frequence)}      "
            + _virgules(f"$\\delta$ = {delta * 1e6:.3g} µm")
        )
        return (
            self.env_haut,
            self.env_bas,
            self.courbe_E,
            self.courbe_B,
            self.trait,
            self.nom,
            self.info,
        )


def formater_frequence(f):
    """« 1,0 MHz », « 2,5 GHz »…"""
    for seuil, unite in ((1e9, "GHz"), (1e6, "MHz"), (1e3, "kHz")):
        if f >= seuil:
            return f"{f / seuil:.2g} {unite}".replace(".", ",")
    return f"{f:.2g} Hz".replace(".", ",")


class ReflexionConducteur(Animation):
    """Une onde plane réfléchie sous incidence normale par un conducteur parfait.

    L'incidente E0 cos(ωt - kz) u_x arrive de z < 0, la réfléchie -E0 cos(ωt + kz) u_x
    repart. Leur somme E = 2E0 sin(kz) sin(ωt) u_x est une onde stationnaire, nulle sur
    le conducteur ; cB = 2E0 cos(kz) cos(ωt) u_y y a un ventre. Le courant surfacique
    j_S = (2E0 / μ0 c) cos(ωt) u_x, dessiné sur la paroi, oscille en phase avec B(0).

    longueur : longueur représentée, en longueurs d'onde
    composantes : dessiner aussi l'incidente et la réfléchie au départ ; trois boutons
        montrent ou masquent chaque courbe, la touche c les deux composantes à la fois
    """

    titre = "Réflexion sur un conducteur parfait"
    bandeau = True

    def __init__(self, longueur=1.5, composantes=True):
        self.longueur = longueur
        self.visibles = {"incidente": composantes, "reflechie": composantes, "somme": True}
        super().__init__(dt=0.004, pas_par_image=2)

    def champs(self, z, t=None):
        """((E_i, E_r, E), (cB_i, cB_r, cB)) en z (en λ), t en périodes, E0 = 1."""
        t = self.t if t is None else t
        w, k = 2 * np.pi, 2 * np.pi
        Ei, Er = np.cos(w * t - k * z), -np.cos(w * t + k * z)
        Bi, Br = np.cos(w * t - k * z), np.cos(w * t + k * z)
        return (Ei, Er, Ei + Er), (Bi, Br, Bi + Br)

    def courant(self, t=None):
        """μ0 c j_S / E0 = cB(0⁻) / E0 = 2 cos(ωt)."""
        t = self.t if t is None else t
        return 2 * np.cos(2 * np.pi * t)

    def initialiser(self, fig):
        self.z = np.linspace(-self.longueur, 0, 400)
        fig.set_size_inches(15, 8)
        self.axE = fig.add_axes((0.07, 0.58, 0.9, 0.35))
        self.axB = fig.add_axes((0.07, 0.19, 0.9, 0.35), sharex=self.axE)
        self.axE.tick_params(labelbottom=False)
        self.lignes = {}
        for ax, nom, couleur, enveloppe in (
            (self.axE, "E", CHAMP_E, np.abs(2 * np.sin(2 * np.pi * self.z))),
            (self.axB, "cB", CHAMP_B, np.abs(2 * np.cos(2 * np.pi * self.z))),
        ):
            ax.axvspan(0, 0.3, color="0.6", lw=0)
            ax.axhline(0, color="black", lw=0.8)
            ax.plot(self.z, enveloppe, "--", lw=1.5, color=GRIS)
            ax.plot(self.z, -enveloppe, "--", lw=1.5, color=GRIS)
            (incidente,) = ax.plot([], [], lw=2, color=ORANGE)
            (reflechie,) = ax.plot([], [], lw=2, color=VERT)
            (somme,) = ax.plot([], [], color=couleur, lw=3.5)
            self.lignes[nom] = (incidente, reflechie, somme)
            ax.set(ylim=(-2.4, 2.4))
            ax.set_ylabel(f"${nom}/E_0$", color=couleur, fontsize=18)
            ax.set_yticks([-2, 0, 2])
        for x, nom, couleur in (
            (0, "incidente →", ORANGE), (0.16, "← réfléchie", VERT), (0.32, "somme", CHAMP_E)
        ):  # fmt: skip
            self.axE.text(x, 1.04, nom, transform=self.axE.transAxes, color=couleur, fontsize=18)
        self.axE.text(
            0.42, 1.04, "(tirets : son enveloppe)", transform=self.axE.transAxes, color=GRIS
        )
        for ax in (self.axE, self.axB):
            ax.text(
                0.27,
                0,
                "conducteur",
                fontsize=16,
                rotation=90,
                color="white",
                ha="right",
                va="center",
            )
        (self.fleche,) = self.axE.plot([], [], color="k", lw=8, solid_capstyle="butt")
        self.axE.text(0.04, 1.8, r"$j_S$", fontsize=20)
        demis = range(int(2 * self.longueur) + 1)
        self.axB.set_xticks(
            [-n / 2 for n in demis],
            ["$0$" if n == 0 else graduation_demi(n).replace("$", "$-", 1) for n in demis],
        )
        self.axB.set(xlim=(-self.longueur, 0.3), xlabel=r"$z$")
        self.horloge(self.axE, "$t = {t:.2f}\\,T$", position=(1, 1.04)).set_ha("right")
        boutons_courbes(self)

    def touche(self, cle):
        if cle == "c":
            composantes = not (self.visibles["incidente"] or self.visibles["reflechie"])
            self.visibles["incidente"] = self.visibles["reflechie"] = composantes
            return True
        return False

    def dessiner(self):
        artistes = []
        for nom, valeurs in zip(("E", "cB"), self.champs(self.z), strict=True):
            for (cle, _), ligne, y in zip(COURBES, self.lignes[nom], valeurs, strict=True):
                ligne.set_data(*((self.z, y) if self.visibles[cle] else ([], [])))
                artistes.append(ligne)
        self.fleche.set_data([0.08, 0.08], [0, 0.8 * self.courant()])
        return [*artistes, self.fleche]


class GuideOndes(Animation):
    """Les modes TE_n d'un guide d'ondes rectangulaire, entre deux plans x = 0 et x = a.

    E = E0 sin(nπx/a) cos(ωt - k_n z) u_y, avec k_n² = ω²/c² - (nπ/a)² : le mode se
    propage au-dessus de sa coupure ω_n = nπc/a, et devient évanescent en dessous,
    E = E0 sin(nπx/a) exp(-κz) cos(ωt). En haut, dans le plan (x, z), soit les lignes
    de B, qui sont les lignes de niveau du potentiel vecteur A_y (E = -∂A/∂t), à
    intervalles égaux pour que leur densité suive |B| ; soit E_y, perpendiculaire au
    plan, en ⊙ (sortant) et ⊗ (entrant) de taille proportionnelle à |E|. En bas, la
    relation de dispersion des trois premiers modes, le point de fonctionnement, et la
    droite ω = ck.

    mode : n, changé par un bouton ou les touches 1, 2, 3
    pulsation : ω/ω_1, réglée au curseur (ω_1 = πc/a, la coupure du mode 1)
    longueur : longueur de guide représentée, en a
    trace : "B" ou "E", changé par un bouton ou la touche b
    """

    titre = "Guide d'ondes rectangulaire"
    bandeau = True

    def __init__(self, mode=1, pulsation=1.5, longueur=6.0, trace="B"):
        self.mode, self.pulsation, self.longueur, self.trace = mode, pulsation, longueur, trace
        super().__init__(dt=0.004, pas_par_image=2)

    def nombre_onde(self, pulsation=None, mode=None):
        """k_n a, réel si le mode se propage, imaginaire pur (i κ a) sinon."""
        p = self.pulsation if pulsation is None else pulsation
        n = self.mode if mode is None else mode
        return np.emath.sqrt((np.pi * p) ** 2 - (n * np.pi) ** 2)

    def vitesses(self):
        """(v_φ/c, v_g/c), ou None si le mode est évanescent."""
        ka = self.nombre_onde()
        if np.iscomplex(ka) or ka == 0:
            return None
        return np.pi * self.pulsation / ka.real, ka.real / (np.pi * self.pulsation)

    def champ(self, X, Z, t=None):
        """E_y/E0 aux points (x/a, z/a), t en périodes de l'onde."""
        return np.real(self._complexe(X, Z, t))

    def potentiel(self, X, Z, t=None):
        """A_y, en unités de E0/ω : E_y = -∂A_y/∂t, B = rot(A_y u_y), d'où
        B_x = -∂A_y/∂z et B_z = ∂A_y/∂x ; ses lignes de niveau sont les lignes de B."""
        return np.real(1j * self._complexe(X, Z, t))

    def _complexe(self, X, Z, t=None):
        """E_y/E0 en notation complexe, exp(i(ωt - kz)), ou exp(iωt - κz) sous la coupure."""
        t = self.t if t is None else t
        ka = self.nombre_onde()
        propagation = np.exp(-ka.imag * Z) if np.iscomplex(ka) else np.exp(-1j * ka.real * Z)
        return np.sin(self.mode * np.pi * X) * propagation * np.exp(2j * np.pi * t)

    def changer_mode(self):
        self.mode = self.mode % 3 + 1

    def changer_trace(self):
        self.trace = "E" if self.trace == "B" else "B"

    def initialiser(self, fig):
        fig.set_size_inches(15, 8)
        self.ax = ax = fig.add_axes((0.06, 0.61, 0.91, 0.32))
        # grille fine pour les lignes de B, grille lâche pour les symboles de E et les flèches
        z, x = np.linspace(0, self.longueur, 300), np.linspace(0, 1, 60)
        self.Z, self.X = np.meshgrid(z, x)
        zs, xs = np.arange(0.125, self.longueur, 0.25), np.arange(0.1, 0.95, 0.1)
        self.Zs, self.Xs = np.meshgrid(zs, xs)
        points = np.column_stack([self.Zs.ravel(), self.Xs.ravel()])
        self.cercles = ax.scatter(*points.T, s=0, facecolors="none", edgecolors=CHAMP_E)
        self.centres = ax.scatter(*points.T, s=0, color=CHAMP_E)
        self.croix = ax.scatter(*points.T, s=0, marker="x", color=CHAMP_E)
        self.fleches = ax.quiver(
            self.Zs,
            self.Xs,
            np.zeros_like(self.Zs),
            np.zeros_like(self.Zs),
            color="0.35",
            scale=30,
            width=0.004,
            pivot="middle",
        )
        self.lignes = None
        for bord in (0, 1):
            ax.axhline(bord, color="black", lw=4)
        ax.set(xlim=(0, self.longueur), ylim=(-0.05, 1.05))
        ax.set(xlabel=r"$z/a$", ylabel=r"$x/a$", yticks=[0, 1])
        self.nom = ax.set_title("", fontsize=18)
        self.axd = axd = fig.add_axes((0.06, 0.2, 0.84, 0.28))
        p = np.linspace(0, 4, 400)
        axd.plot(p, np.pi * p, "--", color=GRIS, lw=1.5)
        axd.text(1.5, 1.62 * np.pi, r"$\omega = ck$", color=GRIS, ha="right", va="bottom")
        for n, couleur in zip((1, 2, 3), (BLEU, ORANGE, VERT), strict=True):
            q = p[p >= n]
            ka = np.sqrt((np.pi * q) ** 2 - (n * np.pi) ** 2)
            axd.plot(q, ka, color=couleur, lw=3)
            axd.text(4.04, ka[-1], f"mode {n}", color=couleur, va="center", fontsize=16)
        (self.point,) = axd.plot([], [], "o", color="black", ms=14, zorder=5)
        self.info = axd.set_title("", loc="left", fontsize=17)
        axd.set(xlim=(0, 4), ylim=(0, 4 * np.pi), xlabel=r"$\omega/\omega_1$", ylabel=r"$k\,a$")
        axd.set(xticks=range(5), yticks=[0, 5, 10])
        self.curseur("pulsation", r"$\omega/\omega_1$", 0.3, 4, couleur="k")
        self.bouton(lambda: f"Mode TE{self.mode}", self.changer_mode)
        self.bouton(lambda: f"Tracé : {self.trace}", self.changer_trace)

    def touche(self, cle):
        if cle in ("1", "2", "3"):
            self.mode = int(cle)
        elif cle == "b":
            self.changer_trace()
        else:
            return False
        return True

    def dessiner(self):
        if self.lignes is not None:
            self.lignes.remove()
            self.lignes = None
        taille = np.zeros(self.Zs.size)
        Bz = Bx = np.zeros_like(self.Zs)
        if self.trace == "B":
            # niveaux également espacés : la densité des lignes suit |B|
            self.lignes = self.ax.contour(
                self.Z,
                self.X,
                self.potentiel(self.X, self.Z),
                levels=np.linspace(-0.875, 0.875, 8),
                linestyles="solid",
                colors=CHAMP_B,
                linewidths=1.8,
            )
            h = 1e-4  # B_x = -∂A/∂z, B_z = ∂A/∂x, par différences finies
            Bx = (
                -(self.potentiel(self.Xs, self.Zs + h) - self.potentiel(self.Xs, self.Zs - h))
                / 2
                / h
            )
            Bz = (
                (self.potentiel(self.Xs + h, self.Zs) - self.potentiel(self.Xs - h, self.Zs))
                / 2
                / h
            )
            self.nom.set_text(f"mode TE$_{self.mode}$ : lignes de $\\vec B$ dans le plan $(x, z)$")
            self.cercles.set_sizes(taille)
            self.centres.set_sizes(taille)
            self.croix.set_sizes(taille)
        else:
            E = self.champ(self.Xs, self.Zs).ravel()
            taille = 180 * np.abs(E)
            self.cercles.set_sizes(taille)
            self.centres.set_sizes(np.where(E > 0, 0.06 * taille, 0))
            self.croix.set_sizes(np.where(E < 0, 0.5 * taille, 0))
            self.nom.set_text(
                f"mode TE$_{self.mode}$ : $E_y$, perpendiculaire au plan (⊙ sortant, ⊗ entrant)"
            )
        # flèches à l'échelle du plus grand |B| possible, k a et nπ (ou κ a et nπ)
        echelle = max(abs(self.nombre_onde()), self.mode * np.pi)
        self.fleches.set_UVC(Bz / echelle, Bx / echelle)
        ka = self.nombre_onde()
        vitesses = self.vitesses()
        if vitesses is None:
            self.point.set_data([self.pulsation], [0])
            texte = f"évanescent : profondeur $1/\\kappa$ = {1 / ka.imag:.2f} $a$"
        else:
            self.point.set_data([self.pulsation], [ka.real])
            vphi, vg = vitesses
            texte = (
                f"$v_\\varphi/c$ = {vphi:.2f}   $v_g/c$ = {vg:.2f}"
                f"   $v_\\varphi v_g/c^2$ = {vphi * vg:.2f}"
            )
        self.info.set_text(_virgules(f"$\\omega/\\omega_1$ = {self.pulsation:.2f}   {texte}"))
        artistes = [self.cercles, self.centres, self.croix, self.fleches]
        if self.lignes is not None:
            artistes.append(self.lignes)
        return [*artistes, self.nom, self.point, self.info]

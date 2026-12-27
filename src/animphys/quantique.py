"""
La mécanique quantique : PaquetLibre, PuitsFini, PuitsInfini et Tunnel.

Les calculs sont dans ``animphys.calculs`` (``libre``, ``puits``, ``schrodinger``).
"""

import numpy as np

from animphys.animation import Animation, Interactif, nombre
from animphys.calculs.libre import GaussienneLibre
from animphys.calculs.puits import PuitsFini as Puits
from animphys.calculs.schrodinger import Schrodinger, gauss, square_barrier

# Ce qu'une couleur veut dire dans PaquetLibre (Ψ en x, φ en p), puis dans PuitsFini. Les
# autres animations les reprennent : Ψ et E en bleu, les niveaux en vert.
COULEUR_X, COULEUR_P = "#1F4E9E", "#C2185B"
PERMIS, INTERDIT = "#00796B", "#C2185B"


class _Densite:
    """Une densité de probabilité, sa bande à un écart type de la moyenne, et l'écart type coté."""

    def __init__(self, ax, abscisses, couleur, nom):
        self.ax, self.abscisses, self.nom = ax, abscisses, nom
        (self.courbe,) = ax.plot([], [], color=couleur)
        self.bande = ax.fill_between([], [], color=couleur, alpha=0.25, lw=0)
        self.moyenne = ax.axvline(0, color=couleur, lw=1.2, ls=":")
        self.cote = ax.annotate(
            "",
            (0, 0),
            (0, 0),
            arrowprops={"arrowstyle": "<->", "color": "k", "lw": 2, "shrinkA": 0, "shrinkB": 0},
        )
        self.texte = ax.text(0, 0, "", fontsize=18, va="center")

    def dessiner(self, densite, moyenne, ecart_type):
        x = self.abscisses
        self.courbe.set_data(x, densite)
        self.bande.set_data(x, densite, 0, where=np.abs(x - moyenne) <= ecart_type)
        self.moyenne.set_xdata([moyenne, moyenne])
        y = 0.607 * np.max(densite)  # l'ordonnée d'une gaussienne à un écart type
        self.cote.set_position((moyenne, y))
        self.cote.xy = (moyenne + ecart_type, y)
        marge = 0.015 * np.ptp(self.ax.get_xlim())
        self.texte.set_position((moyenne + ecart_type + marge, y))
        self.texte.set_text(self.nom)


class PaquetLibre(Animation):
    """Le paquet d'ondes gaussien d'un électron libre : l'inégalité de Heisenberg, et l'étalement.

    Un seul curseur, l'indétermination Δx à t = 0. À gauche, la partie réelle de Ψ et la
    densité de probabilité |Ψ|² ; à droite, la densité de probabilité de l'impulsion |φ(p)|²,
    puis le plan (Δx, Δp), où l'inégalité interdit la zone sous l'hyperbole Δx·Δp = ħ/2.

    L'animation s'ouvre en pause à t = 0 : le point glisse sur l'hyperbole quand on déplace le
    curseur. Le temps lancé, il part vers la droite, d'autant plus vite que Δx était petit :
    Δp ne change pas et Δx croît. Le curseur ne touche pas au temps : en pause à un instant
    plus tardif, il compare les largeurs atteintes à cet instant.

    La solution est exacte (``GaussienneLibre``) ; les échelles ne changent jamais, l'aire
    sous chaque densité vaut 1.

    delta_x : Δx de départ (nm)
    impulsion : p₀ (ħ/nm)
    duree : instant où l'animation s'arrête (fs)
    """

    titre = "Paquet d'ondes libre"
    depart_en_pause = True
    DX_MIN, DX_MAX = 0.4, 2.0

    def __init__(self, delta_x=1.0, impulsion=5.0, duree=20.0):
        self.delta_x, self.p0 = delta_x, impulsion
        super().__init__(dt=0.04, duree=duree)

    @property
    def paquet(self):
        return GaussienneLibre(self.delta_x, self.p0)

    def initialiser(self, fig):
        fig.set_size_inches(15, 8)
        etroit, large = (GaussienneLibre(dx, self.p0) for dx in (self.DX_MIN, self.DX_MAX))
        self.etale = max(etroit.largeur(self.duree), large.largeur(self.duree))
        x = np.linspace(-3 * self.DX_MAX, large.vitesse * self.duree + 3.5 * self.etale, 1500)
        p = self.p0 + np.linspace(-4, 4, 600) * etroit.delta_p
        self.x = x

        self.ax_psi = fig.add_axes((0.06, 0.62, 0.52, 0.33))
        ax_rho = fig.add_axes((0.06, 0.2, 0.52, 0.33), sharex=self.ax_psi)
        ax_p = fig.add_axes((0.66, 0.62, 0.32, 0.33))
        self.ax_plan = fig.add_axes((0.66, 0.2, 0.32, 0.33))

        haut = np.max(np.abs(etroit.psi(x)))
        self.ax_psi.set(xlim=(x[0], x[-1]), ylim=(-1.1 * haut, 1.1 * haut), yticks=[0])
        self.ax_psi.set_title(r"$\mathrm{Re}\,\Psi(x,t)$ et $\pm|\Psi|$", color=COULEUR_X)
        (self.reelle,) = self.ax_psi.plot([], [], color=COULEUR_X, lw=2)
        self.enveloppes = [self.ax_psi.plot([], [], "k", lw=1)[0] for _ in range(2)]

        ax_rho.set(ylim=(0, 1.1 * haut**2), yticks=[0, 1], xlabel="$x$ (nm)")
        ax_rho.set_title(r"$|\Psi(x,t)|^2$ (nm$^{-1}$)", color=COULEUR_X)
        (self.initiale,) = ax_rho.plot([], [], color=COULEUR_X, lw=1.5, ls="--")
        self.position = _Densite(ax_rho, x, COULEUR_X, r"$\Delta x$")
        self.horloge(self.ax_psi, "$t = {t:.0f}$ fs", position=(0.86, 0.85))
        self.invite = self.ax_psi.text(
            0.98, 0.05, "espace : lancer le temps", transform=self.ax_psi.transAxes, ha="right"
        )

        ax_p.set(xlim=(p[0], p[-1]), ylim=(0, 1.1 * np.max(large.densite_p(p))), yticks=[0, 1])
        ax_p.set_xlabel(r"$p_x$ ($\hbar$/nm)", labelpad=2)
        ax_p.set_title(r"$|\varphi(p_x)|^2$ (nm/$\hbar$)", color=COULEUR_P)
        self.impulsion = _Densite(ax_p, p, COULEUR_P, r"$\Delta p_x$")

        self._plan(self.ax_plan, etroit)
        self.curseur(
            "delta_x", r"$\Delta x$ à $t=0$", self.DX_MIN, self.DX_MAX, pas=0.01, couleur=COULEUR_X
        )

    def _plan(self, ax, etroit):
        """Le plan (Δx, Δp) et la zone interdite."""
        dx = np.linspace(0.01, 1.1 * self.etale, 400)
        ax.set(xlim=(0, dx[-1]), ylim=(0, 1.75 * etroit.delta_p))
        ax.locator_params(integer=True)
        ax.fill_between(dx, 1 / (2 * dx), color="0.85", lw=0)
        ax.plot(dx, 1 / (2 * dx), "k", lw=2)
        ax.text(0.04, 0.06, "interdit", transform=ax.transAxes, fontsize=14, color="0.35")
        ax.set_xlabel(r"$\Delta x$ (nm)", color=COULEUR_X)
        ax.set_ylabel(r"$\Delta p_x$ ($\hbar$/nm)", color=COULEUR_P)
        (self.trajet,) = ax.plot([], [], "k", lw=2, ls=":")
        (self.point,) = ax.plot([], [], "o", color="k", ms=13, zorder=5)
        self.produit = ax.text(
            0.97,
            0.94,
            "",
            transform=ax.transAxes,
            ha="right",
            va="top",
            linespacing=1.5,
            fontsize=16,
        )

    def dessiner(self):
        paquet, t = self.paquet, self.t
        psi, largeur = paquet.psi(self.x, t), paquet.largeur(t)
        self.reelle.set_data(self.x, psi.real)
        for signe, courbe in zip((1, -1), self.enveloppes, strict=True):
            courbe.set_data(self.x, signe * np.abs(psi))
        self.initiale.set_data(self.x, np.abs(paquet.psi(self.x)) ** 2)
        self.position.dessiner(np.abs(psi) ** 2, paquet.vitesse * t, largeur)
        self.impulsion.dessiner(
            paquet.densite_p(self.impulsion.abscisses), paquet.p0, paquet.delta_p
        )
        self.trajet.set_data([paquet.delta_x, largeur], [paquet.delta_p] * 2)
        self.point.set_data([largeur], [paquet.delta_p])
        produit = largeur * paquet.delta_p
        minimal = nombre(produit) == nombre(0.5)
        self.produit.set_text(
            rf"$\Delta x$ = {nombre(largeur)} nm    "
            + rf"$\Delta p_x$ = {nombre(paquet.delta_p)} $\hbar$/nm"
            + "\n"
            + rf"$\Delta x\,\Delta p_x$ = {nombre(produit)} $\hbar$ "
            + (r"$= \hbar/2$" if minimal else r"$> \hbar/2$")
        )
        self.invite.set_visible(self.en_pause and t == 0)


class PuitsFini(Interactif):
    """La quantification dans le puits fini : φ, partie évanescente à gauche, diverge à droite,
    sauf aux énergies propres.

    Un seul curseur, l'énergie E. À droite, la solution de l'équation de Schrödinger
    stationnaire intégrée depuis la gauche à cette énergie : elle part vers +∞ ou vers −∞, et
    change de côté à chaque énergie propre, où elle est normalisable. À gauche, le puits et E ;
    les niveaux franchis s'y inscrivent avec leur fonction d'onde, et ceux du puits infini de
    même largeur à côté. La physique est dans ``animphys.calculs.puits.PuitsFini``.

    À moins de ``ACCROCHE`` d'un niveau, le curseur s'y accroche : une énergie propre est une
    valeur exacte, qu'aucun réglage à la main n'atteint.

    Touches : ``n`` (ou le bouton) niveau suivant, ``d`` φ ou |φ|², ``r`` tout effacer.

    profondeur : V₀ (eV)
    largeur : L (nm)
    energie : E de départ (eV)
    """

    titre = "Puits fini : quantification"
    ACCROCHE = 0.004  #: en V₀, soit trois ou quatre pixels du curseur

    def __init__(self, profondeur=5.0, largeur=1.0, energie=0.1):
        self.puits = Puits(profondeur, largeur)
        self.E0 = self.E = self._avant = energie
        self.trouves = set()
        self.densite = False
        super().__init__()

    # ---------- L'énergie et les niveaux trouvés ----------

    @property
    def n(self):
        """Le numéro de l'état lié où le curseur est accroché, ou ``None``."""
        ecarts = np.abs(self.puits.niveaux - self.E)
        i = int(np.argmin(ecarts))
        return i + 1 if ecarts[i] <= self.ACCROCHE * self.puits.profondeur else None

    def demarrer(self):
        self.trouves.clear()
        self._avant = self.E = self.E0
        if self._slider_de:
            self.regler("E", self.E0)
        self.balayer()

    def balayer(self):
        """Inscrit les niveaux franchis depuis la position précédente du curseur."""
        bas, haut = sorted((self._avant, self.E))
        for n, En in enumerate(self.puits.niveaux, start=1):
            if bas <= En <= haut or n == self.n:
                self.trouves.add(n)
        self._avant = self.E

    def niveau_suivant(self):
        """Va au premier niveau au-dessus de E ; au-delà du dernier, revient au premier."""
        accroche = self.ACCROCHE * self.puits.profondeur
        au_dessus = [En for En in self.puits.niveaux if En > self.E + accroche]
        self._avant = au_dessus[0] if au_dessus else self.puits.niveaux[0]
        self.regler("E", self._avant)

    def touche(self, cle):
        if cle == "n":
            self.niveau_suivant()
        elif cle == "d":
            self.densite = not self.densite
        else:
            return False
        return True

    # ---------- Le dessin ----------

    def initialiser(self, fig):
        fig.set_size_inches(15, 8)
        V0, demi = self.puits.profondeur, self.puits.largeur / 2
        self.x = np.linspace(-2.6 * demi, 2.6 * demi, 1001)
        ax = fig.add_axes((0.06, 0.2, 0.36, 0.73))
        infini = fig.add_axes((0.43, 0.2, 0.09, 0.73), sharey=ax)
        self.ax_phi = fig.add_axes((0.57, 0.2, 0.41, 0.73))
        for axe in (ax, self.ax_phi):
            axe.set(xlim=(self.x[0], self.x[-1]), xlabel="$x$ (nm)")
            for bord, dehors in ((-demi, self.x[0]), (demi, self.x[-1])):
                axe.axvspan(bord, dehors, color="0.93", lw=0, zorder=0)

        murs = [self.x[0], -demi, -demi, demi, demi, self.x[-1]]
        ax.plot(murs, [V0, V0, 0, 0, V0, V0], color="k", lw=4)
        ax.set(ylim=(-0.05 * V0, 1.3 * V0), ylabel="énergie (eV)")
        ax.text(self.x[0] + 0.1 * demi, 1.02 * V0, f"$V_0$ = {nombre(V0)} eV", va="bottom")
        self.ligne_E = ax.axhline(0, lw=3)
        self.nom_E = ax.text(self.x[0] + 0.1 * demi, 0, "", va="bottom", fontsize=17)
        infini.axis("off")
        infini.set_title("puits infini", fontsize=14, color="0.35")
        self.niveaux = [self._niveau(ax, infini, n) for n in range(1, self.puits.nombre + 1)]

        self.ax_phi.axhline(0, color="k", lw=0.8)
        self.ax_phi.set_yticks([0])
        (self.gauche,) = self.ax_phi.plot([], [], lw=3.5)
        (self.droite,) = self.ax_phi.plot([], [], lw=3.5)
        self.verdict = self.ax_phi.set_title("", fontsize=18)
        self.nom_phi = self.ax_phi.text(
            0.02, 0.95, "", transform=self.ax_phi.transAxes, va="top", fontsize=18
        )

        self.curseur("E", "$E$", 0, V0, puis=self.balayer, couleur=COULEUR_X)
        self.bouton("Niveau suivant", self.niveau_suivant)

    def _niveau(self, ax, infini, n):
        """Le niveau n, sa fonction d'onde et le niveau du puits infini, cachés tant qu'il
        n'est pas trouvé : (courbe de φ_n, tous les artistes)."""
        En, V0 = self.puits.niveaux[n - 1], self.puits.profondeur
        E_infini = float(self.puits.niveau_infini(n))
        base = ax.axhline(En, color=PERMIS, lw=1.5)
        (courbe,) = ax.plot([], [], color=PERMIS, lw=2.5)
        nom = ax.text(
            0.98 * self.x[-1],
            En,
            f"$E_{{{n}}}$ = {nombre(En)}",
            color=PERMIS,
            ha="right",
            va="bottom",
            fontsize=16,
        )
        artistes = [base, courbe, nom]
        if E_infini < 1.25 * V0:
            (trait,) = infini.plot([0, 1], [E_infini] * 2, color="0.35", lw=2, ls="--")
            valeur = infini.text(
                0.5, E_infini, nombre(E_infini), color="0.35", ha="center", va="bottom", fontsize=15
            )
            artistes += [trait, valeur]
        return courbe, artistes

    def forme(self, phi):
        """φ, ou |φ|² (touche d)."""
        return phi**2 if self.densite else phi

    def dessiner(self):
        n, x = self.n, self.x
        self._dessiner_energies(n)
        phi = self.puits.etat(x, n) if n else self.puits.solution(x, self.E)
        dedans = x <= self.puits.largeur / 2
        phi = self.forme(phi / np.max(np.abs(phi[dedans])))
        self.gauche.set_data(x[dedans], phi[dedans])
        dehors = x >= x[dedans][-1]  # le point commun, pour une courbe sans coupure
        self.droite.set_data(x[dehors], phi[dehors])
        self.gauche.set_color(PERMIS if n else COULEUR_X)
        self.droite.set_color(PERMIS if n else INTERDIT)
        self.ax_phi.set_ylim(-0.1 if self.densite else -1.7, 1.7)
        self.nom_phi.set_text(r"$|\varphi(x)|^2$" if self.densite else r"$\varphi(x)$")
        if n:
            noeuds = "sans nœud" if n == 1 else f"{n - 1} nœud" + "s" * (n > 2)
            parite = "pair" if n % 2 else "impair"
            self.verdict.set_text(f"$n$ = {n} : état lié, {parite}, {noeuds}")
        else:
            signe = "+" if self.densite or self.puits.ecart(self.E) > 0 else "-"
            nom = r"|\varphi|^2" if self.densite else r"\varphi"
            self.verdict.set_text(rf"${nom} \to {signe}\infty$ : non normalisable, $E$ interdite")
        self.verdict.set_color(PERMIS if n else INTERDIT)

    def _dessiner_energies(self, n):
        E, couleur = (self.puits.niveaux[n - 1], PERMIS) if n else (self.E, COULEUR_X)
        self.ligne_E.set_ydata([E, E])
        self.ligne_E.set_color(couleur)
        # accrochée, la ligne porte déjà le nom du niveau ; près de V₀, l'étiquette passe dessous
        cote = "top" if 0.88 * self.puits.profondeur < E else "bottom"
        self.nom_E.set(y=E, text="" if n else f"$E$ = {nombre(E)} eV", color=couleur, va=cote)
        for rang, (courbe, artistes) in enumerate(self.niveaux, start=1):
            etat = self.puits.etat(self.x, rang)
            forme = self.forme(etat / np.max(np.abs(etat)))
            En, hauteur = self.puits.niveaux[rang - 1], 0.07 * self.puits.profondeur
            courbe.set_data(self.x, En + hauteur * forme)
            for artiste in artistes:
                artiste.set_visible(rang in self.trouves)


class PuitsInfini(Animation):
    """Une superposition d'états stationnaires du puits infini de largeur L.

    À gauche, les niveaux E_n = n² E_1, leur fonction d'onde et leur probabilité |c_n|² ; en
    gris, ceux que la superposition ne contient pas. À droite, les parties réelle et
    imaginaire de Ψ(x, t), et la densité de probabilité, à échelles fixes.

    amplitudes, phases : poids et phase initiale des états n = 1, 2, 3…
    (les poids sont normalisés ici)
    largeur : L
    periode : période T₁ = h / E1 = 8 m L² / h de l'état fondamental ; l'état n tourne
        dans le plan complexe n² fois plus vite
    """

    titre = "Puits infini"

    def __init__(self, amplitudes, phases, largeur=1.0, periode=10.0, duree=None):
        c = np.asarray(amplitudes, float)
        self.c = c / np.linalg.norm(c)
        self.phases = np.asarray(phases, float)
        self.n = np.arange(1, len(c) + 1)
        self.L, self.T = largeur, periode
        super().__init__(dt=0.005, pas_par_image=4, duree=duree)

    def etat(self, x, n):
        """L'état stationnaire n, normalisé."""
        return np.sqrt(2 / self.L) * np.sin(n * np.pi * x / self.L)

    def psi(self, x):
        """La fonction d'onde à l'instant t : chaque état tourne à la pulsation 2π n² / T."""
        total = np.zeros_like(x, dtype=complex)
        for n, c, phase in zip(self.n, self.c, self.phases, strict=True):
            total += c * np.exp(1j * (phase - 2 * np.pi * n**2 * self.t / self.T)) * self.etat(x, n)
        return total

    def initialiser(self, fig):
        fig.set_size_inches(15, 8)
        self.x = np.linspace(0, self.L, 400)
        niveaux = fig.add_axes((0.06, 0.1, 0.33, 0.83))
        self.ax_psi = fig.add_axes((0.47, 0.56, 0.5, 0.37))
        ax_rho = fig.add_axes((0.47, 0.1, 0.5, 0.37))
        for ax in (niveaux, self.ax_psi, ax_rho):
            ax.set(xlim=(0, self.L))
            ax.set_xticks([0, self.L / 2, self.L], ["0", "$L/2$", "$L$"])
            ax.spines[["left", "right"]].set_linewidth(4)  # les murs du puits
            ax.spines["top"].set_visible(False)
        self._niveaux(niveaux)

        haut = np.sum(np.abs(self.c)) * np.sqrt(2 / self.L)  # majore |Ψ|
        self.ax_psi.axhline(0, color="k", lw=0.8)
        self.ax_psi.set(ylim=(-1.1 * haut, 1.1 * haut), yticks=[0])
        self.ax_psi.set_title(
            r"$\mathrm{Re}\,\Psi$ (trait plein) et $\mathrm{Im}\,\Psi$ (tirets)",
            color=COULEUR_X,
        )
        (self.reelle,) = self.ax_psi.plot([], [], color=COULEUR_X)
        (self.imaginaire,) = self.ax_psi.plot([], [], color=COULEUR_X, lw=1.8, ls="--")
        self.texte = self.ax_psi.text(
            0.98, 0.9, "", transform=self.ax_psi.transAxes, ha="right", fontsize=17
        )

        ax_rho.set(ylim=(0, 1.1 * haut**2), xlabel="$x$")
        ax_rho.set_yticks([0, 2 / self.L], ["0", "$2/L$"])  # le maximum d'un état stationnaire
        ax_rho.set_title(r"$|\Psi(x,t)|^2$", color=COULEUR_X)
        (self.densite,) = ax_rho.plot([], [], color=COULEUR_X, lw=3)
        self.aire = ax_rho.fill_between([], [], color=COULEUR_X, alpha=0.25, lw=0)

    def _niveaux(self, ax):
        """Les niveaux, leur fonction d'onde à la même échelle, et la probabilité de chacun."""
        for n, c in zip(self.n, self.c, strict=True):
            couleur = PERMIS if c else "0.7"
            ax.axhline(n**2, color=couleur, lw=1.5)
            ax.plot(self.x, n**2 + np.sin(n * np.pi * self.x / self.L), color=couleur)
            ax.text(
                1.03, n**2, f"{nombre(100 * c**2, 0)} %",
                color=couleur, transform=ax.get_yaxis_transform(), va="center", fontsize=17,
            )  # fmt: skip
        ax.set(ylim=(-0.3, self.n[-1] ** 2 + 1.5), xlabel="$x$")
        ax.set_yticks(self.n**2, ["$E_1$", *(f"${n**2}\\,E_1$" for n in self.n[1:])], fontsize=16)
        ax.set_title(
            r"niveaux $n^2E_1$, états $\varphi_n(x)$, probabilités $|c_n|^2$", color=PERMIS
        )

    def dessiner(self):
        valeur = self.psi(self.x)
        module = np.abs(valeur)
        self.reelle.set_data(self.x, valeur.real)
        self.imaginaire.set_data(self.x, valeur.imag)
        self.densite.set_data(self.x, module**2)
        self.aire.set_data(self.x, module**2, 0)
        self.texte.set_text(f"$t$ = {nombre(self.t / self.T)} $T_1$")
        return self.densite, self.aire, self.reelle, self.imaginaire, self.texte


class Tunnel(Animation):
    """Un paquet d'ondes gaussien sur une barrière de hauteur V0, plus haute que son énergie.

    En haut, les énergies : la barrière, et celle du paquet, E. En bas, le module |Ψ| — le
    carré de la partie transmise ne se verrait pas —, la probabilité d'être passé, et, en
    pointillés, le centre d'un paquet libre. Un seul curseur, la largeur de la barrière,
    qui relance le paquet : la transmission décroît presque exponentiellement.

    Unités réduites : ħ = 1. Les longueurs sont comptées en L = ħ / √(2 m V0), la
    longueur de décroissance de ψ dans la barrière.

    hauteur : V0
    largeur : largeur a de la barrière, en L, réglée au curseur
    energie : énergie du paquet, en V0
    masse : m
    depart : position initiale du paquet, en L (négative : à gauche de la barrière)
    finesse : dispersion relative en quantité de mouvement, Δp / p0
    """

    titre = "Effet tunnel"
    CHAMP = 130  #: demi-largeur de la figure, en L ; les murs du calcul sont au-delà

    def __init__(
        self,
        hauteur=1.5,
        largeur=3.0,
        energie=0.2,
        masse=1.9,
        depart=-60,
        finesse=0.11,
        duree=120.0,
    ):
        self.V0, self.m = hauteur, masse
        self.L = 1 / np.sqrt(2 * masse * hauteur)
        self.energie, self.largeur = energie, largeur
        self.x0 = depart * self.L
        self.p0 = np.sqrt(2 * masse * energie * hauteur)  # quantité de mouvement moyenne
        self.largeur_paquet = 1 / (np.sqrt(2) * finesse * self.p0)  # Δx = ħ / (√2 Δp)
        super().__init__(dt=0.01, pas_par_image=50, duree=duree)

    @property
    def a(self):
        """La largeur de la barrière, dans l'unité de longueur du calcul."""
        return self.largeur * self.L

    def demarrer(self):
        # quatre mailles par L : la barrière du calcul a exactement la largeur du curseur
        N, dx = 2**11, self.L / 4
        x = dx * (np.arange(N) - N / 2)
        bord = 0.98 * x[-1]  # des murs aux bords du calcul
        V = square_barrier(x, self.a, self.V0, xlim=(-bord, bord))
        psi = gauss(x, self.largeur_paquet, self.x0, self.p0)
        self.S = Schrodinger(x, psi, V, m=self.m)

    def avancer(self, dt):
        self.S.time_step(dt)

    def initialiser(self, fig):
        fig.set_size_inches(15, 8)
        ax_V = fig.add_axes((0.07, 0.68, 0.9, 0.27))
        ax = fig.add_axes((0.07, 0.2, 0.9, 0.42), sharex=ax_V)
        ax_V.set(xlim=(-self.CHAMP, self.CHAMP), ylim=(0, 1.4), yticks=[0, 1])
        ax_V.set_ylabel("énergie / $V_0$")
        ax_V.tick_params(labelbottom=False)
        (self.barriere,) = ax_V.plot([], [], color="k", lw=4)
        self.nom_a = ax_V.text(0, 1.08, "", color=INTERDIT, fontsize=17, ha="center")
        ax_V.axhline(self.energie, color=COULEUR_X, lw=3)
        ax_V.text(
            -0.98 * self.CHAMP, self.energie + 0.06, f"$E$ = {nombre(self.energie)} $V_0$",
            color=COULEUR_X, fontsize=17,
        )  # fmt: skip

        self.X = self.S.x / self.L
        haut = 2.05 * np.max(np.abs(self.S.psi_x))  # une réflexion totale double |Ψ| au plus
        ax.set(ylim=(0, haut), yticks=[0], xlabel=r"$x/L$ avec $L=\hbar/\sqrt{2mV_0}$")
        ax.set_ylabel(r"$|\Psi(x,t)|$", color=COULEUR_X)
        self.interdits = [axe.axvspan(0, 1, color="0.85", lw=0, zorder=0) for axe in (ax_V, ax)]
        (self.courbe,) = ax.plot([], [], color=COULEUR_X, lw=3)
        self.aire = ax.fill_between([], [], color=COULEUR_X, alpha=0.25, lw=0)
        (self.passe,) = ax.plot([], [], color=PERMIS, lw=3)
        self.centre = ax.axvline(0, color="0.35", ls=":", lw=2)
        self.nom_centre = ax.text(0, 0.5 * haut, "", color="0.35", va="top")
        self.transmis = ax.text(0.015, 0.72, "", transform=ax.transAxes, color=PERMIS, fontsize=19)
        self.temps = ax.text(0.015, 0.88, "", transform=ax.transAxes, fontsize=17)
        # par crans de deux mailles : entre deux nœuds du calcul, rien ne changerait
        self.curseur(
            "largeur", "largeur $a$", 0.5, 5, pas=0.5, puis=self.recommencer, couleur=INTERDIT
        )

    def dessiner(self):
        S, a = self.S, self.largeur
        self.barriere.set_data([-self.CHAMP, 0, 0, a, a, self.CHAMP], [0, 0, 1, 1, 0, 0])
        self.nom_a.set(x=a / 2, text=f"$a$ = {nombre(a, 1)} $L$")
        for bande in self.interdits:
            bande.set_width(a)
        module = np.abs(S.psi_x)
        derriere = S.x > self.a
        self.courbe.set_data(self.X[~derriere], module[~derriere])
        self.passe.set_data(self.X[derriere], module[derriere])
        self.aire.set_data(self.X, module, 0)
        centre = (self.x0 + self.t * self.p0 / self.m) / self.L
        self.centre.set_xdata([centre, centre])
        self.nom_centre.set(x=centre + 2, text="paquet libre")
        probabilite = np.sum(module[derriere] ** 2) * S.dx
        self.transmis.set_text(f"transmis : {nombre(100 * probabilite)} %")
        self.temps.set_text(rf"$t$ = {nombre(self.t * self.V0, 0)} $\hbar/V_0$")
        return (
            self.barriere, self.nom_a, *self.interdits, self.courbe, self.passe, self.aire,
            self.centre, self.nom_centre, self.transmis, self.temps,
        )  # fmt: skip

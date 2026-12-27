"""
Les interférences à deux ondes.

MichelsonLame (anneaux d'égale inclinaison), MichelsonCoin (franges d'égale épaisseur) et
YoungLumiereBlanche (spectre cannelé) sont des figures à curseurs, sans temps
(``Interactif``).
LocalisationCoin montre, dans l'espace, où les franges du coin d'air restent
visibles quand on superpose des ondes planes d'incidences différentes, ajoutées
une à une à mesure qu'on règle l'incidence.

Le calcul commun est ``Spectre`` : une source décrite par des raies (λ_i, poids w_i),
dont chaque raie donne l'éclairement de Fresnel ½ (1 + cos 2πδ/λ_i). Un spectre
continu est découpé en bandes étroites, chacune intégrée exactement (en nombre
d'onde) : la somme ne présente donc pas de « résurgences » parasites aux grandes
différences de marche. La couleur perçue passe par les fonctions colorimétriques
CIE 1931 de ``animphys.calculs.colour_system``, rendues en sRGB.

Les Michelson et les trous d'Young viennent de scripts d'Henri Gonnord (2015).
"""

from dataclasses import dataclass

import numpy as np
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyArrowPatch
from matplotlib.patheffects import withStroke

from animphys.animation import BLEU, GRIS, MAGENTA, Interactif, _virgules
from animphys.calculs.colour_system import CMF, LAMBDAS, SRGB

__all__ = ["LocalisationCoin", "MichelsonCoin", "MichelsonLame", "Spectre", "YoungLumiereBlanche"]

LAMBDA_SODIUM = 589.3  #: longueur d'onde moyenne du doublet du sodium, en nm
ECART_SODIUM = 0.6  #: écart du doublet du sodium (589,0 et 589,6 nm), en nm
_PAS_CONTINU = 1.0  #: largeur (nm) d'une bande d'un spectre continu


@dataclass
class Spectre:
    """Une source : des raies de longueurs d'onde ``raies`` (nm) et de poids ``poids``.

    ``largeurs`` : largeur en nombre d'onde (nm⁻¹) de chaque raie, supposée
    rectangulaire ; 0 pour une raie infiniment fine.
    """

    raies: np.ndarray
    poids: np.ndarray
    largeurs: np.ndarray

    # ---------- Fabriques ----------

    @classmethod
    def monochromatique(cls, longueur_onde: float) -> "Spectre":
        """Une raie unique, de longueur d'onde en nm."""
        return cls(np.array([float(longueur_onde)]), np.ones(1), np.zeros(1))

    @classmethod
    def doublet(cls, longueur_onde: float = LAMBDA_SODIUM, ecart: float = ECART_SODIUM):
        """Deux raies de même intensité, en λ0 ∓ Δλ/2 (nm)."""
        raies = np.array([longueur_onde - ecart / 2, longueur_onde + ecart / 2], float)
        return cls(raies, np.ones(2), np.zeros(2))

    @classmethod
    def carre(cls, longueur_onde: float = 580.0, largeur: float = 400.0) -> "Spectre":
        """Un spectre plat (en λ) de largeur Δλ (nm) centré sur λ0 ; Δλ = 0 : une raie."""
        if largeur <= 0:
            return cls.monochromatique(longueur_onde)
        nombre = max(1, round(largeur / _PAS_CONTINU))
        bords = np.linspace(longueur_onde - largeur / 2, longueur_onde + largeur / 2, nombre + 1)
        raies = (bords[:-1] + bords[1:]) / 2
        largeurs = np.abs(1 / bords[:-1] - 1 / bords[1:])  # largeur de chaque bande en σ
        return cls(raies, np.diff(bords), largeurs)

    @classmethod
    def blanc(cls, lambda_min: float = 380.0, lambda_max: float = 780.0) -> "Spectre":
        """La lumière blanche : un spectre plat sur tout le visible."""
        return cls.carre((lambda_min + lambda_max) / 2, lambda_max - lambda_min)

    @classmethod
    def nomme(cls, nom: str, longueur_onde: float, ecart: float) -> "Spectre":
        """Le spectre ``nom`` : "mono", "doublet" (écart Δλ) ou "carre" (largeur Δλ)."""
        if nom == "mono":
            return cls.monochromatique(longueur_onde)
        if nom == "doublet":
            return cls.doublet(longueur_onde, ecart)
        if nom == "carre":
            return cls.carre(longueur_onde, ecart)
        raise ValueError(f'Spectre inconnu : {nom!r} ("mono", "doublet" ou "carre").')

    # ---------- Interférences ----------

    def _modulations(self, delta: np.ndarray) -> np.ndarray:
        """cos(2πσ_i δ) × sinc(b_i δ) pour chaque raie, forme delta.shape + (raies,)."""
        d = np.asarray(delta, float)[..., np.newaxis]
        return np.cos(2 * np.pi * d / self.raies) * np.sinc(self.largeurs * d)

    def eclairements(self, delta) -> np.ndarray:
        """L'éclairement de chaque raie, ½ (1 + cos 2πδ/λ_i), entre 0 et 1.

        ``delta`` en nm ; forme delta.shape + (raies,).
        """
        return (1 + self._modulations(delta)) / 2

    def eclairement(self, delta) -> np.ndarray:
        """L'éclairement total, rapporté à celui d'une seule voie (entre 0 et 1)."""
        return self.eclairements(delta) @ self.poids / self.poids.sum()

    def visibilite(self, delta) -> np.ndarray:
        """Le contraste des franges en δ : |Σ w_i sinc(b_i δ) e^{2iπδ/λ_i}| / Σ w_i."""
        d = np.asarray(delta, float)[..., np.newaxis]
        phases = np.exp(2j * np.pi * d / self.raies) * np.sinc(self.largeurs * d)
        return np.abs(phases @ self.poids) / self.poids.sum()

    # ---------- Couleurs ----------

    def _cmf(self) -> np.ndarray:
        """Fonctions colorimétriques x̄, ȳ, z̄ aux raies, forme (raies, 3)."""
        return np.stack(
            [np.interp(self.raies, LAMBDAS, CMF[:, j], left=0, right=0) for j in range(3)],
            axis=1,
        )

    def _rgb_lineaire(self, intensites: np.ndarray) -> np.ndarray:
        """rgb linéaire (écrêté à 0) de raies d'intensités données, forme (..., 3)."""
        xyz = intensites @ self._cmf()
        return np.clip(xyz @ (SRGB.T @ SRGB.adaptation).T, 0, None)

    def couleurs(self, delta) -> np.ndarray:
        """La couleur perçue en chaque δ (nm), sRGB entre 0 et 1, forme delta.shape + (3,).

        La source seule (δ = 0) donne sa propre couleur, plus grande composante 1 ;
        l'éclairement s'y ajoute en luminosité : une frange sombre est noire.
        """
        reference = self._rgb_lineaire(self.poids).max()
        rgb = self._rgb_lineaire(self.eclairements(delta) * self.poids)
        return SRGB.encode(rgb / (reference if reference > 0 else 1.0))

    def couleurs_raies(self, intensites=None) -> np.ndarray:
        """La couleur de chaque raie, multipliée par ``intensites`` (entre 0 et 1)."""
        cmf = self._cmf()
        rgb = np.clip(cmf @ (SRGB.T @ SRGB.adaptation).T, 0, None)
        maximum = rgb.max(axis=1, keepdims=True)
        rgb = np.divide(rgb, maximum, out=np.zeros_like(rgb), where=maximum > 0)
        if intensites is not None:
            rgb = rgb * np.asarray(intensites, float)[:, np.newaxis]
        return SRGB.encode(rgb)


# ---------- Michelson ----------


class _Michelson(Interactif):
    """Ce que la lame et le coin d'air ont en commun : la source, l'épaisseur, les curseurs.

    spectre : "mono", "doublet", "carre" (spectre plat de largeur Δλ) ou "blanc"
    longueur_onde : λ0, en nm
    ecart : Δλ, en nm — écart du doublet, ou largeur du spectre plat
    epaisseur : e, épaisseur de la lame d'air équivalente (au centre pour le coin), en mm
    epaisseur_max : borne du curseur d'épaisseur, en mm
    """

    def __init__(
        self,
        spectre="doublet",
        longueur_onde=None,
        ecart=None,
        epaisseur=None,
        epaisseur_max=None,
    ):
        large = spectre in ("carre", "blanc")
        self.nom = "carre" if spectre == "blanc" else spectre
        defauts_lambda = {"blanc": 580.0, "carre": 580.0}
        self.longueur_onde = (
            defauts_lambda.get(spectre, LAMBDA_SODIUM) if longueur_onde is None else longueur_onde
        )
        defauts_ecart = {"blanc": 400.0, "carre": 50.0}
        self.ecart = defauts_ecart.get(spectre, ECART_SODIUM) if ecart is None else ecart
        self.epaisseur_max = (0.02 if large else 1.0) if epaisseur_max is None else epaisseur_max
        self.epaisseur = (0.0 if large else 0.5) if epaisseur is None else epaisseur
        self.ecart_max = 400.0 if large else 5.0
        self.fin = 0.0  # réglage fin de l'épaisseur, en µm
        self.mettre_a_jour_spectre()
        super().__init__()

    def mettre_a_jour_spectre(self):
        self.spectre = Spectre.nomme(self.nom, self.longueur_onde, self.ecart)

    def e_nm(self):
        """L'épaisseur totale (curseur grossier + réglage fin), en nm."""
        return self.epaisseur * 1e6 + self.fin * 1e3

    def curseurs_communs(self):
        self.curseur("epaisseur", "$e$ (mm)", 0, self.epaisseur_max)
        self.curseur("fin", r"réglage fin (µm)", 0, 2)
        self.curseur(
            "longueur_onde", r"$\lambda_0$ (nm)", 380, 780, pas=1, puis=self.mettre_a_jour_spectre
        )
        if self.nom != "mono":
            etiquette = r"$\Delta\lambda$ (nm)"
            self.curseur("ecart", etiquette, 0, self.ecart_max, puis=self.mettre_a_jour_spectre)

    def tracer_profil(self, ax, xlabel):
        """La courbe d'éclairement, et l'enveloppe ½ (1 ± V) du contraste."""
        (self.courbe,) = ax.plot([], [], color="black", lw=2)
        (self.haut,) = ax.plot([], [], "--", color=MAGENTA, lw=2)
        (self.bas,) = ax.plot([], [], "--", color=MAGENTA, lw=2)
        ax.set(ylim=(-0.03, 1.03), xlabel=xlabel, ylabel=r"$\mathcal{E} / 2\mathcal{E}_0$")

    def dessiner_profil(self, x, delta):
        visibilite = self.spectre.visibilite(delta)
        self.courbe.set_data(x, self.spectre.eclairement(delta))
        self.haut.set_data(x, (1 + visibilite) / 2)
        self.bas.set_data(x, (1 - visibilite) / 2)
        return self.courbe, self.haut, self.bas

    def legende_source(self):
        source = rf"$\lambda_0$ = {self.longueur_onde:.0f} nm"
        if self.nom == "mono":
            return source
        if self.nom == "doublet":
            return _virgules(rf"{source}, écart $\Delta\lambda$ = {self.ecart:.2f} nm")
        return rf"{source}, largeur $\Delta\lambda$ = {self.ecart:.0f} nm"


class MichelsonLame(_Michelson):
    """Le Michelson en lame d'air, éclairé par une source étendue : anneaux à l'infini.

    δ = 2 e cos i, l'angle i étant lu sur l'écran au foyer d'une lentille de focale f' :
    r = f' tan i. Rayons des anneaux brillants (centre brillant) : r_k ≈ f' √(kλ0/e).

    spectre, longueur_onde, ecart, epaisseur, epaisseur_max : voir ``_Michelson``
    focale : f', en m
    rayon : rayon du champ observé sur l'écran, en cm
    """

    titre = "Michelson en lame d'air"

    def __init__(self, spectre="doublet", focale=1.0, rayon=10.0, **reglages):
        self.focale, self.rayon = focale, rayon
        super().__init__(spectre, **reglages)

    def delta(self, r_cm):
        """La différence de marche (nm) au rayon r (cm) de l'écran."""
        i = np.arctan(np.asarray(r_cm, float) * 1e-2 / self.focale)
        return 2 * self.e_nm() * np.cos(i)

    def rayon_anneau(self, k):
        """Rayon (cm) du k-ième anneau brillant compté depuis un centre brillant, approché."""
        return self.focale * np.sqrt(k * self.longueur_onde * 1e-9 / (self.e_nm() * 1e-9)) * 1e2

    def initialiser(self, fig):
        R = self.rayon
        self.r = np.linspace(0, R * np.sqrt(2), 3000)
        cote = np.linspace(-R, R, 401)
        X, Y = np.meshgrid(cote, cote)
        self.indices = np.rint(np.hypot(X, Y) / self.r[-1] * (len(self.r) - 1)).astype(int)
        self.x = np.linspace(-R, R, 1500)

        fig.set_size_inches(15, 8)
        image = fig.add_axes((0.06, 0.34, 0.3, 0.54))
        profil = fig.add_axes((0.45, 0.34, 0.52, 0.54))
        self.image = image.imshow(
            np.zeros((*self.indices.shape, 3)), extent=(-R, R, -R, R), origin="lower"
        )
        image.set(xlabel="$x$ (cm)", ylabel="$y$ (cm)", aspect="equal")
        image.set(xticks=[-R, 0, R], yticks=[-R, 0, R])
        self.titre_image = image.set_title("")
        self.tracer_profil(profil, "$x$ (cm), le long d'un diamètre")
        profil.set_xlim(-R, R)
        self.titre_profil = profil.set_title("")
        fig.suptitle(_virgules(f"Michelson en lame d'air, $f'$ = {self.focale:g} m"), fontsize=20)
        self.curseurs_communs()

    def dessiner(self):
        couleurs = self.spectre.couleurs(self.delta(self.r))
        self.image.set_data(couleurs[self.indices])
        e_um = self.e_nm() / 1e3
        p0 = 2 * self.e_nm() / self.longueur_onde
        self.titre_image.set_text(
            _virgules(rf"$e$ = {e_um:.2f} µm, $p_0 = 2e/\lambda_0$ = {p0:.1f}")
        )
        self.titre_profil.set_text(self.legende_source())
        return (self.image, *self.dessiner_profil(self.x, self.delta(np.abs(self.x))))


class MichelsonCoin(_Michelson):
    """Le Michelson en coin d'air d'angle α, observé sur les miroirs : franges rectilignes.

    δ = 2 (e + α x), e étant l'épaisseur au centre du champ ; interfrange i = λ0 / 2α.

    spectre, longueur_onde, ecart, epaisseur, epaisseur_max : voir ``_Michelson``
    angle : α, en mrad
    largeur : largeur du champ observé sur les miroirs, en mm
    """

    titre = "Michelson en coin d'air"

    def __init__(self, spectre="blanc", angle=0.2, largeur=10.0, **reglages):
        self.angle, self.largeur = angle, largeur
        super().__init__(spectre, **reglages)

    def delta(self, x_mm):
        """La différence de marche (nm) à l'abscisse x (mm) du miroir."""
        return 2 * (self.e_nm() + self.angle * 1e-3 * np.asarray(x_mm, float) * 1e6)

    def interfrange(self):
        """L'interfrange λ0 / 2α, en mm."""
        return self.longueur_onde * 1e-6 / (2 * self.angle * 1e-3) if self.angle > 0 else np.inf

    def initialiser(self, fig):
        L = self.largeur
        self.x = np.linspace(-L / 2, L / 2, 1500)
        fig.set_size_inches(15, 8)
        image = fig.add_axes((0.07, 0.75, 0.9, 0.13))
        profil = fig.add_axes((0.07, 0.38, 0.9, 0.3), sharex=image)
        self.image = image.imshow(
            np.zeros((1, len(self.x), 3)), extent=(-L / 2, L / 2, 0, 1), aspect="auto"
        )
        image.set_yticks([])
        image.tick_params(labelbottom=False)
        self.titre_image = image.set_title("")
        self.tracer_profil(profil, "$x$ (mm), sur les miroirs")
        profil.set_xlim(-L / 2, L / 2)
        self.texte = profil.text(0, 1.04, "", transform=profil.transAxes)
        fig.suptitle("Michelson en coin d'air", fontsize=20)
        self.curseur("angle", r"$\alpha$ (mrad)", 0, 1)
        self.curseurs_communs()

    def dessiner(self):
        delta = self.delta(self.x)
        self.image.set_data(self.spectre.couleurs(delta)[np.newaxis])
        e_um = self.e_nm() / 1e3
        self.titre_image.set_text(
            _virgules(
                rf"$\alpha$ = {self.angle:.3f} mrad, $e$ = {e_um:.2f} µm, "
                rf"interfrange $\lambda_0/2\alpha$ = {self.interfrange():.2f} mm"
            )
        )
        self.texte.set_text(self.legende_source())
        return (self.image, self.texte, *self.dessiner_profil(self.x, delta))


# ---------- Trous d'Young ----------


class YoungLumiereBlanche(Interactif):
    """Les trous d'Young éclairés par un spectre plat, et le spectre cannelé d'un point.

    δ = a y / D. Un clic sur les franges (ou les flèches ← →) choisit le point visé :
    son spectre est la source multipliée par ½ (1 + cos 2πδ/λ), qui s'annule pour
    δ = (m + ½) λ — les cannelures, d'autant plus nombreuses que δ est grand.

    longueur_onde : λ0, centre du spectre, en nm
    largeur : Δλ, largeur du spectre plat, en nm (400 : le blanc, 0 : une raie)
    distance_trous : a, en mm
    distance_ecran : D, en m
    champ : demi-largeur du champ observé sur l'écran, en mm
    position : y du point visé, en mm
    """

    titre = "Trous d'Young en lumière blanche"

    def __init__(
        self,
        longueur_onde=580.0,
        largeur=400.0,
        distance_trous=1.0,
        distance_ecran=1.0,
        champ=5.0,
        position=1.5,
    ):
        self.longueur_onde, self.largeur = longueur_onde, largeur
        self.a, self.D = distance_trous, distance_ecran
        self.champ, self.position = champ, position
        self.mettre_a_jour_spectre()
        super().__init__()

    def mettre_a_jour_spectre(self):
        self.spectre = Spectre.carre(self.longueur_onde, self.largeur)
        self.visible = Spectre.carre(580.0, 400.0)  # la grille des couleurs de 380 à 780 nm

    def delta(self, y_mm):
        """La différence de marche (nm) au point d'ordonnée y (mm) : a y / D."""
        return self.a * np.asarray(y_mm, float) / self.D * 1e3

    def initialiser(self, fig):
        fig.set_size_inches(15, 8)
        # à gauche l'écran, à droite le spectre du point visé
        self.ax_image = fig.add_axes((0.06, 0.7, 0.42, 0.16))
        self.ax_profil = fig.add_axes((0.06, 0.29, 0.42, 0.36))
        self.ax_bande = fig.add_axes((0.55, 0.7, 0.42, 0.16))
        self.ax_spectre = fig.add_axes((0.55, 0.29, 0.42, 0.36), sharex=self.ax_bande)

        self.image = self.ax_image.imshow(np.zeros((1, 2, 3)), aspect="auto")
        self.ax_image.set_yticks([])
        self.ax_image.tick_params(labelbottom=False)
        self.ax_image.set_title("Franges sur l'écran")
        self.marque = self.ax_image.axvline(0, color="white", lw=2.5)

        (self.courbe,) = self.ax_profil.plot([], [], color="black", lw=2)
        self.marque_profil = self.ax_profil.axvline(0, color=BLEU, lw=2.5)
        self.ax_profil.set(ylim=(-0.03, 1.03), xlabel="$y$ (mm)")
        self.ax_profil.set_ylabel(r"$\mathcal{E} / 2\mathcal{E}_0$")

        lambdas = self.visible.raies
        self.bande = self.ax_bande.imshow(
            np.zeros((1, len(lambdas), 3)), extent=(lambdas[0], lambdas[-1], 0, 1), aspect="auto"
        )
        self.ax_bande.set_yticks([])
        self.ax_bande.tick_params(labelbottom=False)
        self.titre_bande = self.ax_bande.set_title("")
        (self.source,) = self.ax_spectre.plot([], [], "--", color=GRIS, lw=1.5, label="source")
        (self.cannele,) = self.ax_spectre.plot([], [], color=BLEU, lw=3, label="point visé")
        self.ax_spectre.set(xlim=(lambdas[0], lambdas[-1]), ylim=(-0.03, 1.25))
        self.ax_spectre.set(xlabel=r"$\lambda$ (nm)", ylabel="intensité")
        self.ax_spectre.legend(loc="upper right", ncols=2, frameon=False)

        fig.suptitle(
            _virgules(f"Trous d'Young, $a$ = {self.a:g} mm, $D$ = {self.D:g} m"), fontsize=20
        )
        fig.canvas.mpl_connect("button_press_event", self.viser)
        self.curseur(
            "longueur_onde", r"$\lambda_0$ (nm)", 380, 780, pas=1, puis=self.mettre_a_jour_spectre
        )
        self.curseur(
            "largeur", r"$\Delta\lambda$ (nm)", 0, 400, pas=1, puis=self.mettre_a_jour_spectre
        )
        self.curseur("champ", "champ (mm)", 1, 20)

    def viser(self, event):
        """Un clic sur les franges ou sur la courbe choisit le point visé."""
        if event.inaxes in (self.ax_image, self.ax_profil) and event.xdata is not None:
            self.position = float(event.xdata)
            self._dessin()
            self.fig.canvas.draw_idle()

    def touche(self, cle):
        if cle in ("left", "right"):
            self.position += (1 if cle == "right" else -1) * self.champ / 100
            return True
        return False

    def spectre_vise(self):
        """L'intensité de chaque longueur d'onde visible au point visé (source plate = 1)."""
        lambdas = self.visible.raies
        dans_la_source = np.abs(lambdas - self.longueur_onde) <= self.largeur / 2 + 0.5
        fresnel = (1 + np.cos(2 * np.pi * self.delta(self.position) / lambdas)) / 2
        return dans_la_source * 1.0, dans_la_source * fresnel

    def dessiner(self):
        y = np.linspace(-self.champ, self.champ, 1200)
        delta = self.delta(y)
        self.image.set_data(self.spectre.couleurs(delta)[np.newaxis])
        self.image.set_extent((-self.champ, self.champ, 0, 1))
        self.courbe.set_data(y, self.spectre.eclairement(delta))
        self.ax_profil.set_xlim(-self.champ, self.champ)
        self.marque.set_xdata([self.position])
        self.marque_profil.set_xdata([self.position])

        source, cannele = self.spectre_vise()
        lambdas = self.visible.raies
        self.bande.set_data(self.visible.couleurs_raies(cannele)[np.newaxis])
        self.source.set_data(lambdas, source)
        self.cannele.set_data(lambdas, cannele)
        d = self.delta(self.position)
        texte = rf"$\delta$ = {d:.0f} nm" if abs(d) < 1000 else rf"$\delta$ = {d / 1e3:.2f} µm"
        self.titre_bande.set_text(
            _virgules(f"Spectre au point visé, $y$ = {self.position:.2f} mm, {texte}")
        )
        return self.image, self.courbe, self.bande, self.cannele


# ---------- Localisation des franges du coin d'air ----------


class LocalisationCoin(Interactif):
    """Où se voient les franges d'un coin d'air : l'éclairement dans l'espace, sans écran.

    Les deux miroirs (M1 et l'image M2' de M2) se coupent sur l'arête, en x = 0, z = 0,
    à ±α/2 de leur bissectrice, l'axe des x ; z est la distance à la bissectrice. Une
    onde plane monochromatique, d'incidence i comptée depuis la normale à la
    bissectrice, s'y réfléchit en deux ondes planes qui font entre elles l'angle 2α.
    Elles interfèrent dans tout l'espace : δ = (u1 − u2)·r ≈ 2α (x cos i − z sin i),
    des plans brillants inclinés de i, d'interfrange λ0/2α, dont l'un passe par l'arête.

    En mode superposition (bouton, ou touche s), chaque incidence réglée au curseur
    s'ajoute aux précédentes, et l'on montre la moyenne des éclairements : des ondes
    de directions différentes sont incohérentes. Les incidences intermédiaires sont
    comblées, pour qu'un geste rapide du curseur balaie tout l'intervalle. Loin des
    miroirs, δ dépend de l'incidence et les franges se brouillent ; elles restent
    nettes là où δ ne dépend pas de i au premier ordre, sur la droite z = −x tan i
    issue de l'arête — les miroirs eux-mêmes en incidence quasi normale : les franges
    sont localisées sur le coin. Recommencer (bouton, ou touche r) repart de la seule
    incidence courante.

    Les angles sont vrais — α, i, l'inclinaison des franges, les miroirs dessinés —,
    les tailles non : la figure ne dépend de α qu'à travers λ0/α, et α se compte ici
    en degrés, quand un Michelson en fait des milliradians. Elle s'en déduit à
    l'échelle près : les longueurs sont en µm, pour une longueur d'onde réelle.

    Le champ est centré sur les miroirs : du côté z < 0, derrière eux, ce sont les
    ondes réfléchies prolongées, celles dont une lentille ferait l'image. Le second
    panneau est un écran parallèle à la bissectrice, à la distance z_e (flèches ↑ ↓),
    avec le contraste qu'on y lit.

    angle : α, en degrés
    longueur_onde : λ0, en nm
    incidence : i, en degrés
    ecran : z_e, distance de l'écran à la bissectrice, en µm, négative derrière les miroirs
    largeur : largeur du champ, en x, en µm
    hauteur : hauteur du champ, en z, en µm, de −hauteur/2 à hauteur/2
    superposer : commencer en mode superposition
    """

    titre = "Localisation des franges du coin d'air"

    def __init__(
        self,
        angle=3.0,
        longueur_onde=550.0,
        incidence=0.0,
        ecran=10.0,
        largeur=80.0,
        hauteur=80.0,
        superposer=False,
    ):
        self.angle, self.longueur_onde, self.incidence = angle, longueur_onde, incidence
        self.ecran, self.largeur, self.hauteur = ecran, largeur, hauteur
        self.superposer = superposer
        self.x = np.linspace(-largeur / 2, largeur / 2, 501)
        self.z = np.linspace(-hauteur / 2, hauteur / 2, 401)
        self.X, self.Z = np.meshgrid(self.x, self.z)
        self.x_ecran = np.linspace(-largeur / 2, largeur / 2, 1500)
        super().__init__()

    # ---------- La physique ----------

    def difference_de_marche(self, x, z, incidence):
        """δ = (u1 − u2)·r, en nm, au point (x, z) en µm, pour l'incidence i en degrés.

        u1 et u2 : directions des ondes réfléchies par les miroirs d'inclinaison ±α/2 ;
        les deux miroirs passant par l'origine, les deux ondes y sont en phase.
        """
        i = np.radians(incidence)
        ux, uz = np.sin(i), -np.cos(i)  # l'onde incidente descend vers les miroirs
        dx = dz = 0.0
        for signe in (1, -1):
            theta = signe * np.radians(self.angle) / 2
            nx, nz = -np.sin(theta), np.cos(theta)  # normale au miroir
            projection = ux * nx + uz * nz
            dx = dx + signe * (ux - 2 * projection * nx)
            dz = dz + signe * (uz - 2 * projection * nz)
        return (dx * np.asarray(x, float) + dz * np.asarray(z, float)) * 1e3

    def eclairement(self, x, z, incidences):
        """L'éclairement moyen des ondes d'incidences données (degrés), entre 0 et 1.

        Chaque onde plane donne ½ (1 + cos 2πδ/λ0) ; ondes incohérentes : on moyenne.
        """
        incidences = np.atleast_1d(incidences)
        total = 0.0
        for i in incidences:
            phase = 2 * np.pi * self.difference_de_marche(x, z, i) / self.longueur_onde
            total = total + (1 + np.cos(phase)) / 2
        return total / len(incidences)

    def interfrange(self):
        """L'interfrange sur les miroirs, en µm : λ0 / (2 sin α) ≈ λ0 / 2α."""
        return self.longueur_onde * 1e-3 / (2 * np.sin(np.radians(self.angle)))

    def pas_incidence(self):
        """L'écart (degrés) entre deux incidences comblées : δ y change de λ0/12 au plus."""
        rayon = np.hypot(self.largeur / 2, self.hauteur / 2) * 1e3  # nm
        return np.degrees(self.longueur_onde / 12 / (2 * np.radians(self.angle) * rayon))

    def entre(self, depart, arrivee):
        """Les incidences ajoutées en allant de depart à arrivee (exclu, inclus) :
        les milieux d'intervalles égaux, chacun d'au plus ``pas_incidence``."""
        nombre = max(1, int(np.ceil(abs(arrivee - depart) / self.pas_incidence())))
        milieux = (np.arange(nombre) + 0.5) / nombre
        return depart + (arrivee - depart) * milieux

    @staticmethod
    def contraste(profil):
        """(max − min) / (max + min)."""
        haut, bas = np.max(profil), np.min(profil)
        return (haut - bas) / (haut + bas) if haut + bas > 0 else 0.0

    # ---------- Les réglages ----------

    def demarrer(self):
        """Une seule onde, l'incidence courante : la superposition repart de là."""
        self.vues = []
        self.somme = np.zeros_like(self.X)
        self.somme_ecran = np.zeros_like(self.x_ecran)
        self.ajouter([float(self.incidence)])
        self.derniere = float(self.incidence)

    def ajouter(self, incidences):
        incidences = list(incidences)
        n = len(incidences)
        self.somme += self.eclairement(self.X, self.Z, incidences) * n
        self.somme_ecran += self.eclairement(self.x_ecran, self.ecran, incidences) * n
        self.vues.extend(incidences)

    def regler_incidence(self):
        """Le curseur i a bougé : on remplace la figure, ou on l'ajoute aux précédentes."""
        if not self.superposer:
            self.demarrer()
        elif self.incidence != self.derniere:
            self.ajouter(self.entre(self.derniere, self.incidence))
        self.derniere = float(self.incidence)

    def regler_ecran(self):
        self.ecran = min(max(self.ecran, -self.hauteur / 2), self.hauteur / 2)
        self.somme_ecran = self.eclairement(self.x_ecran, self.ecran, self.vues) * len(self.vues)

    def basculer_superposition(self):
        self.superposer = not self.superposer
        self.demarrer()

    def etiquette_bouton(self):
        return "Une seule onde (s)" if self.superposer else "Superposer (s)"

    def touche(self, cle):
        if cle == "s":
            self.basculer_superposition()
            return True
        if cle in ("up", "down"):
            self.ecran += (1 if cle == "up" else -1) * self.hauteur / 50
            self.regler_ecran()
            return True
        return False

    # ---------- La figure ----------

    def initialiser(self, fig):
        fig.set_size_inches(13, 8)
        L, H = self.largeur, self.hauteur
        grille = GridSpec(2, 2, figure=fig, width_ratios=[1, 1.15], height_ratios=[1, 2.2])
        self.ax = fig.add_subplot(grille[:, 0])
        self.ax_bande = fig.add_subplot(grille[0, 1])
        self.ax_profil = fig.add_subplot(grille[1, 1], sharex=self.ax_bande)

        ax = self.ax
        self.espace = ax.imshow(
            self.somme,
            extent=(-L / 2, L / 2, -H / 2, H / 2),
            origin="lower",
            cmap="gray",
            vmin=0,
            vmax=1,
        )
        ax.set(xlim=(-L / 2, L / 2), ylim=(-H / 2, H / 2), aspect="equal")
        ax.set(xlabel="$x$ (µm), le long de la bissectrice", ylabel="$z$ (µm)")
        contour = [withStroke(linewidth=4, foreground="black")]
        self.miroirs = []
        for nom, couleur in (("$M_1$", "tab:orange"), ("$M_2'$", "tab:cyan")):
            (ligne,) = ax.plot([], [], color=couleur, lw=3.5, path_effects=contour, zorder=4)
            texte = ax.text(
                0.97 * L / 2,
                0,
                nom,
                color=couleur,
                ha="right",
                fontsize=15,
                fontweight="bold",
                path_effects=contour,
                zorder=4,
            )
            self.miroirs.append((ligne, texte))
        ax.plot([0], [0], "o", color="red", ms=8, zorder=5)
        self.fleche = FancyArrowPatch(
            (0, H), (0, 0), arrowstyle="-|>", mutation_scale=22, lw=2.5, path_effects=contour
        )
        ax.add_patch(self.fleche)
        self.eventail = [ax.plot([], [], ":", lw=2, path_effects=contour)[0] for _ in range(2)]
        self.ligne_ecran = ax.axhline(0, lw=2.5, path_effects=contour)
        self.texte_ecran = ax.text(0.98 * L / 2, 0, "écran", ha="right", va="bottom", fontsize=12)
        self.titre_espace = ax.set_title("", fontsize=14)

        self.bande = self.ax_bande.imshow(
            np.zeros((1, len(self.x_ecran), 3)), extent=(-L / 2, L / 2, 0, 1), aspect="auto"
        )
        self.ax_bande.set_yticks([])
        self.ax_bande.tick_params(labelbottom=False)
        self.titre_bande = self.ax_bande.set_title("", fontsize=14)
        (self.courbe,) = self.ax_profil.plot([], [], color="black", lw=2)
        self.ax_profil.set(xlim=(-L / 2, L / 2), ylim=(-0.03, 1.03))
        self.ax_profil.set(xlabel="$x$ (µm), sur l'écran", ylabel=r"$\mathcal{E} / 2\mathcal{E}_0$")
        self.texte_contraste = self.ax_profil.text(
            0, 1.03, "", transform=self.ax_profil.transAxes, fontsize=14
        )

        fig.suptitle("Localisation des franges du coin d'air", fontsize=20)
        self.bouton(self.etiquette_bouton, self.basculer_superposition)
        self.bouton("Recommencer (r)", self.recommencer)
        self.curseur("angle", r"$\alpha$ (°)", 0.5, 10, puis=self.recommencer)
        self.curseur("longueur_onde", r"$\lambda_0$ (nm)", 380, 780, pas=1, puis=self.recommencer)
        self.curseur("incidence", "$i$ (°)", -30, 30, puis=self.regler_incidence)
        self.curseur("ecran", "$z_e$ (µm)", -H / 2, H / 2, puis=self.regler_ecran)

    def _depart(self, incidence, longueur):
        """Le point d'où part la flèche d'incidence i (degrés), qui vise l'arête."""
        i = np.radians(incidence)
        s = min(longueur, 0.97 * self.largeur / 2 / max(abs(np.sin(i)), 1e-9))
        return -s * np.sin(i), s * np.cos(i)

    def dessiner(self):
        H, L = self.hauteur, self.largeur
        n = len(self.vues)
        couleur = Spectre.monochromatique(self.longueur_onde).couleurs_raies()[0]
        self.espace.set_data(self.somme / n)

        # l'onde courante, et l'éventail des incidences superposées
        self.fleche.set_positions(self._depart(self.incidence, 0.45 * H), (0, 0))
        self.fleche.set_color(couleur)
        bornes = (min(self.vues), max(self.vues))
        for ligne, bord in zip(self.eventail, bornes, strict=True):
            x0, z0 = self._depart(bord, 0.45 * H)
            ligne.set_data([x0, 0], [z0, 0])
            ligne.set_color(couleur)
            ligne.set_visible(self.superposer and bornes[1] > bornes[0])

        # les miroirs, d'inclinaison ±α/2
        for (ligne, texte), signe in zip(self.miroirs, (1, -1), strict=True):
            pente = np.tan(signe * np.radians(self.angle) / 2)
            ligne.set_data([-L / 2, L / 2], [-pente * L / 2, pente * L / 2])
            texte.set_y(0.97 * pente * L / 2 + (0.02 if signe > 0 else -0.06) * H)

        source = rf"$\alpha$ = {self.angle:.1f}°, $\lambda_0$ = {self.longueur_onde:.0f} nm"
        if self.superposer:
            onde = (
                rf"{n} incidence(s) superposée(s), "
                rf"de {bornes[0]:.1f}° à {bornes[1]:.1f}°".replace("-", "−")
            )
        else:
            onde = rf"une onde plane, $i$ = {self.incidence:.1f}°".replace("-", "−")
        self.titre_espace.set_text(_virgules(f"{source}\n{onde}"))

        # l'écran
        self.ligne_ecran.set_ydata([self.ecran])
        self.ligne_ecran.set_color(couleur)
        self.texte_ecran.set_y(self.ecran + 0.01 * H)
        profil = self.somme_ecran / n
        spectre = Spectre.monochromatique(self.longueur_onde)
        self.bande.set_data(spectre.couleurs_raies(profil)[np.newaxis])
        self.courbe.set_data(self.x_ecran, profil)
        self.titre_bande.set_text(
            _virgules(
                rf"Sur un écran parallèle à la bissectrice, $z_e$ = {self.ecran:.1f} µm"
            ).replace("-", "−")
        )
        self.texte_contraste.set_text(
            _virgules(
                rf"contraste $C$ = {self.contraste(profil):.2f}, "
                rf"interfrange $\lambda_0/2\alpha$ = {self.interfrange():.2f} µm"
            )
        )
        return (self.espace, self.bande, self.courbe)

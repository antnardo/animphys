"""
L'électrochimie.

TroisElectrodes : le montage à trois électrodes. On impose la tension U entre l'électrode de
travail et la contre-électrode ; le point de fonctionnement se déplace sur leurs deux courbes
i-E. C'est une figure à un seul curseur, sans temps (``Interactif``).
"""

from dataclasses import dataclass

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Rectangle
from matplotlib.text import Text
from scipy.optimize import brentq

from animphys.animation import Interactif

__all__ = ["Electrode", "PointDeFonctionnement", "TroisElectrodes", "point_de_fonctionnement"]

F_SUR_RT = 96485.332 / (8.314463 * 298.15)  # en V^-1, à 25 °C

# Ce qu'une couleur veut dire, partout sur la figure.
IMPOSE, MESURE, DEDUIT = "#C2185B", "#00796B", "#555555"
COULEUR_ET, COULEUR_CE = "#1F4E9E", "#D2691E"

OXYDATION_FER, REDUCTION_FER = "Fe²⁺ → Fe³⁺ + e⁻", "Fe³⁺ + e⁻ → Fe²⁺"
OXYDATION_EAU, REDUCTION_EAU = "2 H₂O → O₂ + 4 H⁺ + 4 e⁻", "2 H⁺ + 2 e⁻ → H₂"


@dataclass(frozen=True)
class Electrode:
    """Une électrode de platine dans une solution acide (pH 0) de Fe3+ et Fe2+, et sa courbe i-E.

    Le courant est compté du circuit vers la solution : positif pour une oxydation (anode),
    négatif pour une réduction (cathode). C'est la somme de trois courants :

    - le couple Fe3+/Fe2+ : la loi de Butler-Volmer (coefficient de transfert 1/2), où les
      concentrations sont celles de la surface, abaissées par la diffusion. Elles sont affines
      en i, ce qui donne i explicitement, avec ses deux paliers ±``palier`` ;
    - l'oxydation de l'eau en O2 et la réduction de H+ en H2, sans palier : nulles jusqu'au
      potentiel d'équilibre, puis exponentielles, et valant 1 mA/cm² à la surtension donnée.

    Potentiels en V par rapport à l'ESH, densités de courant en mA/cm², courants en mA.
    Seuls les trois potentiels standard sont des données ; le reste, ce sont des valeurs de modèle.
    """

    surface: float = 1.0  # cm²
    E_fer: float = 0.77  # E°(Fe3+/Fe2+), les deux ions à la même concentration
    echange: float = 0.3  # densité de courant d'échange du couple du fer : un couple plutôt lent
    palier: float = 2.0  # densité de courant limite de diffusion, la même pour les deux ions
    E_O2: float = 1.23  # E°(O2/H2O), à pH 0
    surtension_O2: float = 0.50  # à 1 mA/cm²
    E_H2: float = 0.0  # E°(H+/H2), à pH 0
    surtension_H2: float = -0.10  # à 1 mA/cm², sur platine poli
    pente: float = 0.026  # V : un mur monte d'une décade tous les 60 mV

    def fer(self, E):
        """Le courant du couple Fe3+/Fe2+ au potentiel E."""
        x = F_SUR_RT * (np.asarray(E, dtype=float) - self.E_fer) / 2
        anodique, cathodique = self.echange * np.exp(x), self.echange * np.exp(-x)
        frein = 1 + (anodique + cathodique) / self.palier
        return self.surface * (anodique - cathodique) / frein

    def eau(self, E):
        """Le courant du mur du solvant au potentiel E : O2 s'il est positif, H2 sinon."""
        E = np.asarray(E, dtype=float)
        oxydation = self._mur(E - self.E_O2, self.surtension_O2)
        reduction = self._mur(self.E_H2 - E, -self.surtension_H2)
        return self.surface * (oxydation - reduction)

    def _mur(self, ecart, surtension):
        """Une densité de courant nulle si ecart <= 0, et de 1 mA/cm² à la surtension."""
        return np.expm1(np.maximum(ecart, 0) / self.pente) / np.expm1(surtension / self.pente)

    def courant(self, E):
        """Le courant total au potentiel E, strictement croissant : la courbe i-E."""
        return self.fer(E) + self.eau(E)

    def reactions(self, E: float) -> list[str]:
        """Les réactions en cours : celles qui font plus de 1 % du courant."""
        total = float(self.courant(E))
        if abs(total) < SEUIL_COURANT:
            return []
        fer, eau = float(self.fer(E)), float(self.eau(E))
        noms = (OXYDATION_FER, OXYDATION_EAU) if total > 0 else (REDUCTION_FER, REDUCTION_EAU)
        return [nom for nom, i in zip(noms, (fer, eau), strict=True) if i / total > 0.01]


SEUIL_COURANT = 0.005  # mA : en dessous, l'affichage donne i = 0


@dataclass(frozen=True)
class PointDeFonctionnement:
    """L'état du montage sous une tension U : potentiels en V/ESH, courant en mA."""

    U: float
    E: float  # électrode de travail
    E_CE: float  # contre-électrode
    i: float  # courant de l'électrode de travail ; la contre-électrode a -i


def point_de_fonctionnement(
    travail: Electrode, contre: Electrode, U: float, resistance: float = 0.0
) -> PointDeFonctionnement:
    """Le point de fonctionnement sous la tension U = E - E_CE + r i (r en ohms, i en mA).

    Le courant qui entre par l'électrode de travail ressort par la contre-électrode :
    i_ET(E) + i_CE(E_CE) = 0, avec E_CE = E - U + r i_ET(E). Le membre de gauche croît
    strictement avec E : la racine est unique. Les deux potentiels d'abandon l'encadrent,
    celui de la contre-électrode décalé de U ; leur écart borne aussi celui de E_CE à son
    potentiel d'abandon, ce qui évite d'évaluer une exponentielle loin de la solution.
    """
    bornes = sorted((travail.E_fer, contre.E_fer + U))
    ecart = bornes[1] - bornes[0]

    def potentiel_CE(E: float) -> float:
        return E - U + resistance * 1e-3 * float(travail.courant(E))

    def bilan(E: float) -> float:
        E_CE = np.clip(potentiel_CE(E), contre.E_fer - ecart, contre.E_fer + ecart)
        return float(travail.courant(E) + contre.courant(E_CE))

    E = bornes[0] if ecart == 0 else brentq(bilan, *bornes, xtol=1e-13)
    return PointDeFonctionnement(U, E, potentiel_CE(E), float(travail.courant(E)))


def nombre(x: float, decimales: int = 2) -> str:
    """Un nombre signé à la française : +1,20 ; −0,35 ; 0,00."""
    texte = f"{x:+.{decimales}f}"
    if float(texte) == 0:
        texte = texte[1:]
    return texte.replace("-", "−").replace(".", ",")


class _Fleche:
    """Une flèche qu'on déplace, retourne ou cache."""

    def __init__(self, ax: Axes, couleur: str, lw: float = 3, taille: float = 22) -> None:
        self._note = ax.annotate(
            "",
            (0, 0),
            (0, 0),
            arrowprops={
                "arrowstyle": "-|>",
                "color": couleur,
                "lw": lw,
                "mutation_scale": taille,
                "shrinkA": 0,
                "shrinkB": 0,
            },
            annotation_clip=False,
        )

    def poser(self, depart, arrivee, visible: bool = True) -> None:
        self._note.set_position(depart)
        self._note.xy = arrivee
        self._note.set_visible(visible)


class _Montage:
    """Le schéma du montage : ce qui est imposé et mesuré s'y lit là où on l'impose et le mesure.

    Les flèches des tensions sont fixes et leurs valeurs algébriques ; celles du courant et
    des électrons donnent le sens réel, d'où leur étiquette |i|.
    """

    X_REF, X_ET, X_CE = 1.1, 4.1, 9.2
    X_V, X_A, X_G = 2.6, 5.7, 7.6
    Y_FIL = 8.0

    def __init__(self, ax: Axes) -> None:
        self.ax = ax
        ax.set(xlim=(0, 10), ylim=(0, 10.9), aspect="equal")
        ax.axis("off")
        self._circuit()
        self._becher()
        y = self.Y_FIL + 1.15
        self.fleche_ref, self.fleche_U = _Fleche(ax, MESURE), _Fleche(ax, IMPOSE)
        self.fleche_ref.poser((self.X_REF, y), (self.X_ET - 0.1, y))
        self.fleche_U.poser((self.X_CE, y), (self.X_ET + 0.1, y))
        self.texte_ref = self._valeur(self.X_V - 0.15, y + 0.9, MESURE)
        self.texte_U = self._valeur((self.X_ET + self.X_CE) / 2 + 0.15, y + 0.9, IMPOSE)
        self.texte_i = self._valeur(self.X_A + 0.95, self.Y_FIL - 1.45, MESURE)

        self.fleche_i = _Fleche(ax, MESURE, lw=0)
        self.fleche_solution = _Fleche(ax, MESURE)
        self.electrons = (_Fleche(ax, "k", lw=0), _Fleche(ax, "k", lw=0))
        self.noms_courants = [
            ax.text(4.65, self.Y_FIL + 0.25, "$|i|$", color=MESURE, ha="center", fontsize=18),
            ax.text(6.65, 4.75, "$|i|$", color=MESURE, ha="center", fontsize=18),
            ax.text(self.X_ET - 0.2, 7.2, "e⁻", ha="right", va="center", fontsize=17),
            ax.text(self.X_CE - 0.2, 7.2, "e⁻", ha="right", va="center", fontsize=17),
        ]
        self.bilans = [self._bilan(2.45, COULEUR_ET), self._bilan(7.6, COULEUR_CE)]

    def _circuit(self) -> None:
        ax, y = self.ax, self.Y_FIL
        ax.plot([self.X_REF, self.X_REF, self.X_ET], [6.4, y, y], "k", lw=1.5)
        ax.plot([self.X_ET, self.X_ET, self.X_CE, self.X_CE], [6.4, y, y, 6.4], "k", lw=2.5)
        for x, lettre, couleur in (
            (self.X_V, "V", MESURE),
            (self.X_A, "A", MESURE),
            (self.X_G, "G", IMPOSE),
        ):
            ax.add_patch(Circle((x, y), 0.55, fc="white", ec=couleur, lw=3, zorder=3))
            ax.text(x, y, lettre, color=couleur, fontsize=20, ha="center", va="center", zorder=4)
        ax.text(self.X_V, y - 1.0, "$i = 0$", ha="center", fontsize=15, color=DEDUIT)

    def _becher(self) -> None:
        ax = self.ax
        ax.add_patch(Rectangle((0.3, 3.1), 9.5, 2.4, fc="#DCEBF7", ec="none", zorder=0))
        ax.plot([0.3, 0.3, 9.8, 9.8], [5.9, 3.1, 3.1, 5.9], "k", lw=2)
        for x, nom, couleur in (
            (self.X_REF, "ECS", DEDUIT),
            (self.X_ET, "ET", COULEUR_ET),
            (self.X_CE, "CE", COULEUR_CE),
        ):
            ax.plot([x, x], [3.8, 6.4], color=couleur, lw=9, solid_capstyle="butt", zorder=2)
            cote = -1 if nom == "CE" else 1
            ax.text(
                x + 0.25 * cote,
                5.95,
                nom,
                color=couleur,
                fontsize=17,
                weight="bold",
                ha="right" if nom == "CE" else "left",
                va="center",
            )
        ax.text(6.65, 3.5, "Fe³⁺, Fe²⁺, H⁺", ha="center", va="center", fontsize=15)

    def _valeur(self, x: float, y: float, couleur: str) -> Text:
        """Un cadre qui porte une valeur : plein si elle est imposée, blanc si elle est mesurée."""
        plein = couleur == IMPOSE
        return self.ax.text(
            x,
            y,
            "",
            ha="center",
            va="center",
            fontsize=16,
            color="white" if plein else couleur,
            zorder=5,
            bbox={"fc": couleur if plein else "white", "ec": couleur, "lw": 2, "pad": 5},
        )

    def _bilan(self, x: float, couleur: str) -> tuple[Text, Text]:
        titre = self.ax.text(
            x, 2.35, "", color=couleur, ha="center", va="center", fontsize=19, weight="bold"
        )
        return titre, self.ax.text(x, 1.85, "", ha="center", va="top", fontsize=15, linespacing=1.5)

    def dessiner(self, point: PointDeFonctionnement, E_ref: float, reactions) -> None:
        self.texte_U.set_text(f"imposé : $U$ = {nombre(point.U)} V")
        self.texte_ref.set_text(f"mesuré : $E - E_{{ref}}$\n= {nombre(point.E - E_ref)} V")
        self.texte_i.set_text(f"mesuré : $i$ = {nombre(point.i)} mA")

        passe = abs(point.i) >= SEUIL_COURANT
        s = 1 if point.i > 0 else -1  # +1 : le courant va de ET à CE dans la solution
        y = self.Y_FIL
        self.fleche_i.poser((4.65 + 0.3 * s, y), (4.65 - 0.3 * s, y), passe)
        self.fleche_solution.poser((6.65 - 1.7 * s, 4.45), (6.65 + 1.7 * s, 4.45), passe)
        for fleche, x, sens in zip(self.electrons, (self.X_ET, self.X_CE), (s, -s), strict=True):
            fleche.poser((x, 7.2 - 0.3 * sens), (x, 7.2 + 0.3 * sens), passe)
        for texte in self.noms_courants:
            texte.set_visible(passe)

        noms = ("ET", "CE") if passe else ("ET : équilibre", "CE : équilibre")
        for (titre, texte), nom, signe, liste in zip(
            self.bilans, noms, (s, -s), reactions, strict=True
        ):
            role, reaction = ("ANODE", "oxydation") if signe > 0 else ("CATHODE", "réduction")
            titre.set_text(f"{nom} : {role}" if passe else nom)
            texte.set_text("\n".join([reaction, *liste]) if passe else "")


class _Courbes:
    """Les deux courbes i-E sur les mêmes axes, leur point, et les tensions sur l'axe des E."""

    I_MAX, I_MIN = 6.0, -8.6
    Y_U, Y_REF = -5.6, -7.7  # les ordonnées des deux flèches de tension

    def __init__(self, ax: Axes, travail: Electrode, contre: Electrode, E_ref: float) -> None:
        self.ax, self.E_ref = ax, E_ref
        E = np.linspace(-0.35, 2.05, 1500)
        ax.plot(E, travail.courant(E), color=COULEUR_ET, lw=3.5)
        ax.plot(E, contre.courant(E), color=COULEUR_CE, lw=3.5)
        ax.axhline(0, color="k", lw=1)
        ax.set(xlim=(E[0], E[-1]), ylim=(self.I_MIN, self.I_MAX), yticks=range(-4, 7, 2))
        ax.set_xlabel("$E$ (V/ESH)", fontsize=17)
        ax.set_ylabel("$i$ (mA)", fontsize=17)
        ax.spines[["top", "right"]].set_visible(False)

        ax.plot([E_ref, E_ref], [self.I_MIN, self.Y_REF + 0.5], color=DEDUIT, lw=2)
        self.nom_E_ref = ax.text(0, self.Y_REF, "$E_{ref}$", va="center", color=DEDUIT)
        for x, y, nom, couleur, cote in (
            (1.84, 5.2, "ET", COULEUR_ET, "left"),
            (1.70, 5.2, "CE", COULEUR_CE, "right"),
            (1.84, 3.6, "O₂", DEDUIT, "left"),
            (-0.2, -5.0, "H₂", DEDUIT, "right"),
        ):
            gras = "normal" if couleur == DEDUIT else "bold"
            ax.text(x, y, nom, color=couleur, ha=cote, va="center", fontsize=17, weight=gras)

        couleurs = (COULEUR_ET, COULEUR_CE)
        self.niveaux = [ax.axhline(0, color=c, lw=2, ls="--") for c in couleurs]
        self.rappels = [ax.plot([], [], color=c, lw=1.5, ls=":")[0] for c in couleurs]
        self.points = [
            ax.plot([], [], "o", color=c, ms=ms, mec="k", mew=1.5, zorder=6)[0]
            for c, ms in zip(couleurs, (20, 13), strict=True)  # confondus à U = 0, on voit les deux
        ]
        self.noms = [
            ax.text(
                1.01, 0, nom, color=c, fontsize=19, va="center", transform=ax.get_yaxis_transform()
            )
            for nom, c in zip(("$i$", "$-i$"), couleurs, strict=True)
        ]
        self.fleche_U, self.fleche_ref = _Fleche(ax, IMPOSE), _Fleche(ax, MESURE)
        self.nom_U = ax.text(0, self.Y_U + 0.25, "$U$", color=IMPOSE, fontsize=19, ha="center")
        self.nom_ref = ax.text(
            0, self.Y_REF + 0.25, "$E - E_{ref}$", color=MESURE, fontsize=17, ha="center"
        )
        self.ohmique = ax.plot([], [], color=DEDUIT, lw=6, solid_capstyle="butt")[0]
        self.deduit = ax.text(
            0.03,
            0.97,
            "",
            transform=ax.transAxes,
            va="top",
            fontsize=16,
            color=DEDUIT,
            linespacing=1.5,
            bbox={"fc": "white", "ec": DEDUIT, "lw": 2, "ls": "--", "pad": 6},
        )

    def dessiner(self, point: PointDeFonctionnement) -> None:
        etats = ((point.E, point.i, self.Y_REF), (point.E_CE, -point.i, self.Y_U))
        for k, (E, i, bas) in enumerate(etats):
            self.points[k].set_data([E], [i])
            self.niveaux[k].set_ydata([i, i])
            self.rappels[k].set_data([E, E], [i, bas])
        ecart = max(abs(point.i), 0.45) * (1 if point.i >= 0 else -1)  # les deux noms se lisent
        self.noms[0].set_y(ecart)
        self.noms[1].set_y(-ecart)

        # U part de E_CE ; la chute ohmique, s'il y en a une, est ce qui dépasse de E.
        visible = abs(point.U) > 0.02
        fin = point.E_CE + point.U
        self.fleche_U.poser((point.E_CE, self.Y_U), (fin, self.Y_U), visible)
        self.nom_U.set_visible(visible)
        self.nom_U.set_x((point.E_CE + fin) / 2)
        self.ohmique.set_data([point.E, fin], [self.Y_U, self.Y_U])
        self.fleche_ref.poser((self.E_ref, self.Y_REF), (point.E, self.Y_REF))
        self.nom_ref.set_x((self.E_ref + point.E) / 2)
        cote = 1 if self.E_ref > point.E else -1  # le nom de E_ref, du côté libre de la flèche
        self.nom_E_ref.set_x(self.E_ref + 0.03 * cote)
        self.nom_E_ref.set_ha("right" if cote < 0 else "left")
        marge = " " * 14
        self.deduit.set_text(
            f"déduit :  $E$ = {nombre(point.E)} V\n{marge}$E_{{CE}}$ = {nombre(point.E_CE)} V"
        )


class TroisElectrodes(Interactif):
    """Le montage à trois électrodes : on impose U, le point se déplace sur les deux courbes i-E.

    Le système : deux électrodes de platine dans la même
    solution acide de Fe3+ et Fe2+, et une électrode au calomel (ECS) comme référence.

    - imposé : U = E - E_CE, la tension du générateur, seul curseur ;
    - mesuré : i, qui entre dans l'électrode de travail (ET), et E - E_ref, que lit le
      voltmètre, dont la branche n'est parcourue par aucun courant ;
    - déduit : E, puis le potentiel E_CE de la contre-électrode (CE).

    Le même courant traverse les deux électrodes : i pour ET, -i pour CE. Selon le signe
    de U, ET est l'anode ou la cathode. Voir ``Electrode`` pour les courbes et
    ``point_de_fonctionnement`` pour la résolution, numérique.

    tension : U de départ, en V
    surface, surface_contre : aires de ET et de CE, en cm² ; une CE plus grande a des paliers
        plus hauts, et n'est pas la première à limiter le courant
    resistance : r, résistance de la solution entre ET et CE, en ohms. À 0, U = E - E_CE
        exactement ; sinon U = E - E_CE + r i, et le trait gris au bout
        de la flèche U est r i
    reference : potentiel de l'électrode de référence, en V/ESH
    """

    titre = "Montage à trois électrodes"
    U_MAX = 1.85

    def __init__(
        self,
        tension: float = 0.0,
        surface: float = 1.0,
        surface_contre: float = 2.0,
        resistance: float = 0.0,
        reference: float = 0.25,
    ) -> None:
        self.U = tension
        self.travail, self.contre = Electrode(surface), Electrode(surface_contre)
        self.resistance, self.reference = resistance, reference
        super().__init__()

    def initialiser(self, fig: Figure) -> None:
        fig.set_size_inches(15, 8)
        self.montage = _Montage(fig.add_axes((0.005, 0.1, 0.45, 0.9)))
        ax = fig.add_axes((0.52, 0.19, 0.44, 0.79))
        self.courbes = _Courbes(ax, self.travail, self.contre, self.reference)
        self.curseur("U", "$U$ imposée", -self.U_MAX, self.U_MAX, pas=0.01, couleur=IMPOSE)

    def dessiner(self) -> None:
        point = point_de_fonctionnement(self.travail, self.contre, self.U, self.resistance)
        self.point = point
        reactions = self.travail.reactions(point.E), self.contre.reactions(point.E_CE)
        self.montage.dessiner(point, self.reference, reactions)
        self.courbes.dessiner(point)

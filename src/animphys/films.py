"""Deux animations toutes faites, pour les scripts qui calculent d'abord et montrent ensuite.

Un script d'algorithme garde son calcul en clair ; il n'a plus qu'à confier le résultat
à l'une de ces deux classes :

- ``Film`` passe une suite de courbes y(x), une par instant ;
- ``Trace`` dessine des chemins (x, y) au fur et à mesure, l'un après l'autre.
"""

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
from matplotlib.figure import Figure

from animphys.animation import Animation

__all__ = ["Film", "Trace"]


class Film(Animation):
    """Les courbes ``profils[n]`` en fonction de x, l'une après l'autre.

    Paramètres
    ----------
    x : les abscisses (N points)
    profils : tableau (images × N), une courbe par image
    temps : l'instant de chaque image (par défaut, son numéro)
    format_temps : texte de l'horloge, où ``{t}`` est l'instant de l'image
    xlabel, ylabel, ylim : habillage des axes (ylim : par défaut, l'étendue des profils)
    couleur, taille : couleur de la courbe et taille (largeur, hauteur) de la figure, en
        pouces ; par défaut, celles de matplotlib
    pas_par_image : images du film sautées à chaque image affichée
    boucle : recommencer au bout du film
    """

    def __init__(
        self,
        x: npt.ArrayLike,
        profils: npt.ArrayLike,
        temps: npt.ArrayLike | None = None,
        *,
        format_temps: str = "$t = {t:.3g}$",
        xlabel: str = "$x$",
        ylabel: str = "",
        ylim: tuple[float, float] | None = None,
        couleur: str | None = None,
        taille: tuple[float, float] | None = None,
        pas_par_image: int = 1,
        boucle: bool = False,
        intervalle: int = 30,
    ) -> None:
        self.x = np.asarray(x, float)
        self.profils = np.asarray(profils, float)
        if self.profils.ndim != 2 or self.profils.shape[1] != self.x.size:
            raise ValueError("profils doit être un tableau (images × len(x)).")
        nombre = self.profils.shape[0]
        self.temps = np.arange(nombre, dtype=float) if temps is None else np.asarray(temps, float)
        if self.temps.shape != (nombre,):
            raise ValueError("temps doit donner un instant par profil.")
        self.format_temps = format_temps
        self.xlabel, self.ylabel = xlabel, ylabel
        self.couleur, self.taille = couleur, taille
        self.ylim = ylim or (float(self.profils.min()), float(self.profils.max()))
        super().__init__(
            dt=1,
            pas_par_image=pas_par_image,
            duree=nombre - 1,
            boucle=boucle,
            intervalle=intervalle,
        )

    def demarrer(self) -> None:
        self.numero = 0

    def initialiser(self, fig: Figure) -> None:
        if self.taille is not None:
            fig.set_size_inches(self.taille)
        ax = fig.add_subplot()
        ax.set(xlim=(self.x[0], self.x[-1]), ylim=self.ylim)
        ax.set(xlabel=self.xlabel, ylabel=self.ylabel)
        (self.courbe,) = ax.plot([], [], color=self.couleur)
        self.texte = ax.text(0.02, 0.93, "", transform=ax.transAxes)

    def avancer(self, dt: float) -> None:
        self.numero += 1

    def dessiner(self):
        self.courbe.set_data(self.x, self.profils[self.numero])
        self.texte.set_text(self.format_temps.format(t=self.temps[self.numero]))
        return self.courbe, self.texte


class Trace(Animation):
    """Des chemins (x, y) dessinés point par point, l'un après l'autre, chacun de sa couleur.

    Paramètres
    ----------
    chemins : une suite de couples (x, y) de tableaux de même longueur
    pas_par_image : points ajoutés à chaque image
    egal : même échelle sur les deux axes
    limites : (xmin, xmax, ymin, ymax) ; par défaut, ce que couvrent les chemins
    noms : le nom de chaque chemin, en légende à droite du graphe (par défaut, aucun)
    couleurs, taille : couleur de chaque chemin et taille (largeur, hauteur) de la figure,
        en pouces ; par défaut, celles de matplotlib
    """

    def __init__(
        self,
        chemins: Sequence[tuple[npt.ArrayLike, npt.ArrayLike]],
        *,
        pas_par_image: int = 1,
        egal: bool = True,
        limites: tuple[float, float, float, float] | None = None,
        xlabel: str = "$x$",
        ylabel: str = "$y$",
        noms: Sequence[str] | None = None,
        couleurs: Sequence[str] | None = None,
        taille: tuple[float, float] | None = None,
        boucle: bool = False,
        intervalle: int = 30,
    ) -> None:
        self.chemins = [(np.asarray(x, float), np.asarray(y, float)) for x, y in chemins]
        if not self.chemins:
            raise ValueError("Il faut au moins un chemin.")
        self.egal = egal
        self.limites = limites or self._limites()
        self.xlabel, self.ylabel = xlabel, ylabel
        self.noms, self.couleurs, self.taille = noms, couleurs, taille
        super().__init__(dt=1, pas_par_image=pas_par_image, boucle=boucle, intervalle=intervalle)

    def _limites(self) -> tuple[float, float, float, float]:
        xs = np.concatenate([x for x, _ in self.chemins])
        ys = np.concatenate([y for _, y in self.chemins])
        marge = 0.05 * max(np.ptp(xs), np.ptp(ys), 1e-12)
        return xs.min() - marge, xs.max() + marge, ys.min() - marge, ys.max() + marge

    def demarrer(self) -> None:
        self.chemin = 0  # le chemin en cours
        self.points = 1  # ses points déjà dessinés
        if hasattr(self, "lignes"):
            for ligne in self.lignes:
                ligne.set_data([], [])

    def initialiser(self, fig: Figure) -> None:
        if self.taille is not None:
            fig.set_size_inches(self.taille)
        self.ax = fig.add_subplot()
        self.ax.axis(self.limites)
        if self.egal:
            self.ax.set_aspect("equal")
        self.ax.set(xlabel=self.xlabel, ylabel=self.ylabel)
        couleurs = self.couleurs or [None] * len(self.chemins)
        self.lignes = [self.ax.plot([], [], color=couleur)[0] for couleur in couleurs]
        if self.noms:
            self.ax.legend(self.lignes, self.noms, loc="upper left", bbox_to_anchor=(1.03, 1))

    def avancer(self, dt: float) -> None:
        x, _ = self.chemins[self.chemin]
        if self.points < len(x):
            self.points += 1
        elif self.chemin + 1 < len(self.chemins):
            self.chemin += 1
            self.points = 1
        else:
            self.fini = True

    def dessiner(self):
        x, y = self.chemins[self.chemin]
        self.lignes[self.chemin].set_data(x[: self.points], y[: self.points])
        return self.lignes

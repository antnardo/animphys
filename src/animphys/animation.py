"""La classe ``Animation`` : ce que toutes les animations ont en commun.

Une animation a trois choses à elle — un état, un pas, un dessin — et
partage tout le reste : la figure, la boucle des images, la pause, la vitesse, le
retour au début, les curseurs, l'horloge. La sous-classe écrit les trois premières ;
``run()`` fait le reste.

Commandes, les mêmes partout :

- un clic dans la figure, ou la barre d'espace : pause, et reprise ;
- ``+`` et ``-`` : deux fois plus de pas par image, ou deux fois moins ;
- ``r`` : retour à l'état initial.

Une sous-classe peut déclarer des curseurs (``curseur``) et des boutons (``bouton``) ;
un clic sur l'un d'eux ne met pas en pause.
"""

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.backend_bases import KeyEvent, MouseEvent
from matplotlib.figure import Figure
from matplotlib.text import Text
from matplotlib.ticker import ScalarFormatter
from matplotlib.widgets import Button, Slider

__all__ = ["STYLE", "Animation", "Interactif", "nombre"]

#: Réglages de matplotlib pour la projection en classe. ``r`` est retiré des touches
#: de matplotlib (où il ramène la vue d'origine) pour servir au retour au début, et
#: ``s`` (où il sauvegarde la figure, qui reste à ctrl+s ou cmd+s) pour les animations.
STYLE: dict[str, Any] = {
    "figure.figsize": (11, 6.5),
    "font.size": 14,
    "axes.titlesize": 15,
    "axes.labelsize": 15,
    "legend.fontsize": 13,
    "lines.linewidth": 2.5,
    "lines.markersize": 9,
    "keymap.home": ["h", "home"],
    "keymap.save": ["ctrl+s", "cmd+s"],
}

#: Les couleurs des animations, une par grandeur : ni rouge ni bleu purs, lisibles projetés.
BLEU, MAGENTA, VERT, ORANGE, GRIS = "#1F4E9E", "#C2185B", "#00796B", "#D2691E", "0.35"

_HAUTEUR_CURSEUR = 0.045  # part de la hauteur de la figure prise par un curseur
_DEPLACEMENT_MAX = 5  # au-delà de ce déplacement (en pixels), un clic est un glisser


def nombre(x: float, decimales: int = 2) -> str:
    """Un nombre avec une virgule décimale."""
    return f"{x:.{decimales}f}".replace(".", ",")


def _virgules(texte: str) -> str:
    """Le texte avec des virgules décimales ; entre accolades dans une formule $…$, où une
    virgule nue serait suivie d'une espace."""
    morceaux = texte.split("$")
    return "$".join(
        re.sub(r"(?<=\d)\.(?=\d)", "{,}" if rang % 2 else ",", morceau)
        for rang, morceau in enumerate(morceaux)
    )


class _Virgule(ScalarFormatter):
    """Les graduations ordinaires de matplotlib, avec une virgule décimale."""

    def __call__(self, x: float, pos: int | None = None) -> str:
        return _virgules(super().__call__(x, pos))


@dataclass
class _Curseur:
    """Un curseur déclaré par ``Animation.curseur``, construit par ``run()``."""

    attribut: str
    etiquette: str
    vmin: float
    vmax: float
    pas: float | None
    puis: Callable[[], None] | None
    couleur: str | None


@dataclass
class _Bouton:
    """Un bouton déclaré par ``Animation.bouton``, construit par ``run()``."""

    etiquette: str | Callable[[], str]
    action: Callable[[], None]


class Animation:
    """Une animation : la mise en scène, sans la physique.

    La sous-classe écrit :

    - ``demarrer()`` : l'état initial. Appelé par ``run()``, puis par la touche ``r`` ;
    - ``initialiser(fig)`` : les axes et les artistes, une seule fois ;
    - ``avancer(dt)`` : un pas de la physique (par défaut, rien : une animation dont
      le dessin ne dépend que de ``self.t`` n'a rien à y mettre) ;
    - ``dessiner()`` : met les artistes à jour d'après l'état ;
    - ``touche(cle)``, si elle veut d'autres commandes : rend ``True`` si elle a
      traité la touche.

    Elle peut aussi poser ``fini = True`` dans ``avancer`` : l'animation s'arrête
    là, comme au bout de ``duree``.

    Paramètres
    ----------
    dt : durée d'un pas de calcul
    pas_par_image : pas de calcul entre deux images ; ``+`` et ``-`` le changent
    duree : instant où l'animation s'arrête (``None`` : jamais)
    boucle : au bout de ``duree``, repartir du début plutôt que s'arrêter
    intervalle : temps entre deux images, en millisecondes
    """

    titre = "Animation"  #: nom de la fenêtre
    anime = True  #: False : pas de temps, la figure ne se redessine qu'aux réglages
    #: True : à chaque image, seuls les artistes rendus par ``dessiner`` (et les horloges)
    #: sont redessinés, le reste de la figure — axes, graduations, titres — restant en
    #: image de fond. Bien plus rapide quand le dessin est lourd, mais ``dessiner`` doit
    #: alors rendre *tous* les artistes qui changent d'une image à l'autre.
    blit = False
    #: True : l'animation s'ouvre en pause sur l'état initial, le temps de le commenter.
    depart_en_pause = False
    #: True : les boutons et les curseurs tiennent sur une seule rangée, au bas de la figure.
    bandeau = False

    def __init__(
        self,
        *,
        dt: float = 0.01,
        pas_par_image: int = 1,
        duree: float | None = None,
        boucle: bool = False,
        intervalle: int = 30,
    ) -> None:
        self.dt = dt
        self.pas_par_image = pas_par_image
        self.duree = duree
        self.boucle = boucle
        self.intervalle = intervalle
        self.t = 0.0
        self.fini = False
        self.en_pause = False
        self.fig: Figure | None = None
        self._curseurs: list[_Curseur] = []
        self._sliders: list[Slider] = []
        self._slider_de: dict[str, Slider] = {}
        self._boutons: list[_Bouton] = []
        self._widgets_boutons: list[Button] = []
        self._horloges: list[tuple[Text, str]] = []
        self._clic: tuple[float, float] | None = None
        self._film: FuncAnimation | None = None

    # ---------- À écrire dans la sous-classe ----------

    def demarrer(self) -> None:
        """L'état initial."""

    def initialiser(self, fig: Figure) -> None:
        """Les axes et les artistes."""
        raise NotImplementedError

    def avancer(self, dt: float) -> None:
        """Un pas de la physique, de durée dt."""

    def dessiner(self) -> Iterable[Artist] | None:
        """Met les artistes à jour d'après l'état."""

    def touche(self, cle: str) -> bool:
        """Une commande propre à l'animation ; ``True`` si la touche est traitée."""
        return False

    # ---------- Outils pour la sous-classe ----------

    def curseur(
        self,
        attribut: str,
        etiquette: str,
        vmin: float,
        vmax: float,
        *,
        pas: float | None = None,
        puis: Callable[[], None] | None = None,
        couleur: str | None = None,
    ) -> None:
        """Un curseur sous la figure, qui règle ``self.<attribut>`` entre vmin et vmax.

        La valeur de départ est celle de l'attribut. ``puis`` est appelé après
        chaque changement, quand le changement demande de recalculer quelque chose.
        ``couleur`` est pour le curseur unique d'une figure : plus gros, de cette couleur,
        et sans sa valeur, que la figure affiche elle-même. À appeler dans ``initialiser``.
        """
        self._curseurs.append(_Curseur(attribut, etiquette, vmin, vmax, pas, puis, couleur))

    def bouton(self, etiquette: str | Callable[[], str], action: Callable[[], None]) -> None:
        """Un bouton à gauche des curseurs, qui appelle ``action`` quand on clique dessus.

        ``etiquette`` peut être une fonction : le texte du bouton est alors relu à chaque
        image (« Superposer » / « Une seule onde »). À appeler dans ``initialiser``.
        """
        self._boutons.append(_Bouton(etiquette, action))

    def regler(self, attribut: str, valeur: float) -> None:
        """Déplace le curseur de ``attribut`` (et donc l'attribut) : pour un bouton."""
        self._slider_de[attribut].set_val(valeur)

    def horloge(self, ax: Axes, format: str = "$t = {t:.2f}$", position=(0.02, 0.93)) -> Text:
        """Un texte dans ax, réécrit à chaque image avec ``format.format(t=self.t)``."""
        texte = ax.text(*position, "", transform=ax.transAxes)
        self._horloges.append((texte, format))
        return texte

    # ---------- La boucle ----------

    def run(self, montrer: bool = True) -> "Animation":
        """Crée la figure et lance l'animation ; ``montrer=False`` ne l'affiche pas."""
        with plt.rc_context(STYLE):
            self.fig = plt.figure(self.titre)
            self.recommencer()
            self.initialiser(self.fig)
            self._franciser()
            self._construire_curseurs()
            self.fig.canvas.mpl_connect("button_press_event", self._appui)
            self.fig.canvas.mpl_connect("button_release_event", self._relache)
            self.fig.canvas.mpl_connect("key_press_event", self._touche)
            if self.anime:
                self.en_pause = self.depart_en_pause
                self._film = FuncAnimation(
                    self.fig,
                    self.image,
                    init_func=self._premiere_image,
                    interval=self.intervalle,
                    blit=self.blit,
                    cache_frame_data=False,
                )
            else:
                self._dessin()
            if montrer:
                plt.show()
        return self

    def recommencer(self) -> None:
        """Retour à l'instant 0 et à l'état initial."""
        self.t = 0.0
        self.fini = False
        self.demarrer()

    def image(self, _numero: int = 0) -> list[Artist]:
        """Une image : ``pas_par_image`` pas de calcul, puis le dessin."""
        if self.en_pause:  # ouverture en pause : le film ne s'arrête qu'une fois parti
            self._film.pause()
            return self._dessin()
        for _ in range(self.pas_par_image):
            if self.fini:
                break
            self.avancer(self.dt)
            self.t += self.dt
            if self.duree is not None and self.t >= self.duree - self.dt / 2:
                self.fini = True
        if self.fini and self.boucle:
            self.recommencer()
        return self._dessin()

    def basculer_pause(self) -> None:
        """Pause, ou reprise."""
        if self._film is not None:
            if self.en_pause:
                self._film.resume()
            else:
                self._film.pause()
        self.en_pause = not self.en_pause

    # ---------- Interne ----------

    def _premiere_image(self) -> list[Artist]:
        return self._dessin()

    def _dessin(self) -> list[Artist]:
        artistes = list(self.dessiner() or [])
        for texte, format in self._horloges:
            texte.set_text(_virgules(format.format(t=self.t)))
            artistes.append(texte)
        for b, widget in zip(self._boutons, self._widgets_boutons, strict=True):
            if callable(b.etiquette):
                widget.label.set_text(b.etiquette())
        return artistes

    def _franciser(self) -> None:
        """Des virgules décimales sur les axes dont les graduations sont celles par défaut."""
        for ax in self.fig.axes:
            for axe in (getattr(ax, f"{nom}axis", None) for nom in "xyz"):
                if axe is not None and type(axe.get_major_formatter()) is ScalarFormatter:
                    virgule = _Virgule()
                    virgule.__dict__.update(axe.get_major_formatter().__dict__)
                    axe.set_major_formatter(virgule)

    def _construire_curseurs(self) -> None:
        for rang, b in enumerate(reversed(self._boutons)):
            axe = self.fig.add_axes((0.02, 0.03 + rang * 1.6 * _HAUTEUR_CURSEUR, 0.14, 0.06))
            texte = b.etiquette() if callable(b.etiquette) else b.etiquette
            widget = Button(axe, texte)
            widget.label.set_fontsize(12)
            widget.on_clicked(self._clic_bouton(b))
            self._widgets_boutons.insert(0, widget)
        rangees = max(len(self._curseurs), round(1.6 * len(self._boutons)))
        if not rangees:
            return
        bas = 0.04 + _HAUTEUR_CURSEUR * rangees
        self.fig.subplots_adjust(bottom=bas + 0.08)
        for rang, c in enumerate(reversed(self._curseurs)):
            axe = self.fig.add_axes((0.25, 0.03 + rang * _HAUTEUR_CURSEUR, 0.5, 0.025))
            slider = Slider(
                axe, c.etiquette, c.vmin, c.vmax, valinit=getattr(self, c.attribut), valstep=c.pas
            )
            slider.valtext.set_text(_virgules(slider.valtext.get_text()))
            slider.on_changed(self._reglage(c))
            if c.couleur is not None:
                axe.set_position((0.2, 0.035, 0.6, 0.035))
                slider.poly.set_facecolor(c.couleur)
                slider.vline.set_visible(False)
                slider.label.set(color=c.couleur, fontsize=18)
                slider.valtext.set_visible(False)
            self._sliders.append(slider)
            self._slider_de[c.attribut] = slider
        if self.bandeau:
            self._ranger_en_bandeau()

    def _ranger_en_bandeau(self) -> None:
        """Les boutons à gauche, puis les curseurs, côte à côte au bas de la figure."""
        x, bas = 0.02, 0.03
        for widget in self._widgets_boutons:
            widget.ax.set_position((x, bas, 0.105, 0.055))
            x += 0.115
        part = (0.98 - x) / max(1, len(self._sliders))
        for slider in self._sliders[::-1]:  # construits du dernier au premier
            slider.vline.set_visible(False)
            slider.ax.set_position((x + 0.055, bas + 0.012, part - 0.11, 0.03))
            x += part

    def _reglage(self, c: _Curseur) -> Callable[[float], None]:
        def regler(valeur: float) -> None:
            texte = self._slider_de[c.attribut].valtext
            texte.set_text(_virgules(texte.get_text()))
            if c.pas is not None and float(c.pas).is_integer():
                valeur = int(valeur)
            setattr(self, c.attribut, valeur)
            if c.puis is not None:
                c.puis()
            if (self.en_pause or not self.anime) and self.fig is not None:
                self._dessin()
                self.fig.canvas.draw_idle()

        return regler

    def _clic_bouton(self, b: _Bouton) -> Callable[[MouseEvent], None]:
        def cliquer(_event: MouseEvent) -> None:
            b.action()
            if self.fig is not None:
                self._dessin()
                self.fig.canvas.draw_idle()

        return cliquer

    def _sur_un_curseur(self, event: MouseEvent) -> bool:
        widgets = [*self._sliders, *self._widgets_boutons]
        return any(event.inaxes is widget.ax for widget in widgets)

    def _appui(self, event: MouseEvent) -> None:
        self._clic = None if self._sur_un_curseur(event) else (event.x, event.y)

    def _relache(self, event: MouseEvent) -> None:
        """Un clic sans glisser met en pause : un glisser fait tourner une vue 3D."""
        if not self.anime or self._clic is None or event.inaxes is None:
            return
        deplacement = abs(event.x - self._clic[0]) + abs(event.y - self._clic[1])
        if deplacement <= _DEPLACEMENT_MAX:
            self.basculer_pause()
        self._clic = None

    def _touche(self, event: KeyEvent) -> None:
        cle = event.key
        if cle == " " and self.anime:
            self.basculer_pause()
        elif cle == "+":
            self.pas_par_image *= 2
        elif cle == "-":
            self.pas_par_image = max(1, self.pas_par_image // 2)
        elif cle == "r":
            self.recommencer()
        elif not self.touche(cle):
            return
        if self.fig is not None:
            self._dessin()
            self.fig.canvas.draw_idle()


class Interactif(Animation):
    """Une figure à curseurs, sans temps : seuls les réglages la redessinent.

    Même interface qu'``Animation`` — ``initialiser``, ``dessiner``, ``curseur``,
    ``touche`` —, sans ``avancer`` ni pause : un Michelson se règle, il ne défile pas.
    """

    anime = False

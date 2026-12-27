"""
Le traitement du signal.

Fenetrage : un cosinus échantillonné pendant une durée finie, sa transformée de Fourier
discrète (N points) et le spectre continu du signal fenêtré en fond. C'est une figure à curseurs,
sans temps (``Interactif``).
"""

import numpy as np
from matplotlib.figure import Figure

from animphys.animation import BLEU, MAGENTA, Interactif, nombre


class Fenetrage(Interactif):
    """Un cosinus échantillonné à fe pendant tau : N points, N/2 fréquences, un spectre.

    Le signal est échantillonné à la fréquence fe pendant la durée tau, soit
    N = fe·tau points (en haut, les points noirs sur le morceau observé). L'analyse de
    Fourier le traite comme s'il se répétait avec la période tau (pointillés). Le spectre
    (en bas) est cadré sur la bande utile [0, fe/2], fixe puisque fe ne se règle pas : ses
    points sont les fréquences n/tau, n = 0 à N/2, que ``np.fft.rfft`` calcule sur les N
    échantillons, normalisée pour qu'une raie seule vaille 1 ; la courbe magenta est le
    spectre continu du signal fenêtré, un sinus cardinal de largeur 1/tau. Le titre
    donne N et f0·tau. Quand f0·tau est entier, la répétition recolle au signal et la
    transformée ne voit qu'une raie ; sinon la raie fuit sur les points voisins.

    Si l'on choisit fe < 2·f0, la transformée montre le repliement : la raie est à l'image
    repliée de f0 dans [0, fe/2], tracée en pointillés bleus et signalée dans le titre.
    Près de 0 et de fe/2, les points s'écartent un peu du sinus cardinal (interférence
    avec l'image à fréquence négative), mais la courbe garde son sens.

    Le bouton ramène f0 à ``periodes``/tau, donc f0·tau entier : un seul point non nul.

    N est l'entier le plus proche de fe·tau. Les échantillons sont alors espacés de
    tau/N exactement, pour que le morceau reste de durée tau : la fréquence d'échantillonnage
    effective N/tau et la borne N/(2·tau) du spectre peuvent différer un peu de fe et de
    fe/2 quand fe·tau n'est pas entier ; l'axe reste cadré sur fe/2.

    frequence : f0, en Hz
    duree : tau, durée d'observation, en s
    echantillonnage : fe, en Hz, fixé dans le script (sans curseur) ; au-dessus de 2·f0
        (le curseur f0 monte à 20 Hz, donc fe > 40 Hz), sinon le spectre se replie
    periodes : nombre entier de périodes que rend le bouton « sans fuite »
    """

    titre = "Fenêtrage d'un signal"
    bandeau = True

    def __init__(
        self,
        frequence: float = 5.0,
        duree: float = 2.0,
        echantillonnage: int = 50,
        periodes: int = 10,
    ) -> None:
        self.f0, self.tau, self.fe, self.periodes = frequence, duree, int(echantillonnage), periodes
        super().__init__()

    @staticmethod
    def signal(t, f0):
        """Le cosinus de fréquence f0."""
        return np.cos(2 * np.pi * f0 * np.asarray(t))

    @staticmethod
    def spectre(f, f0, tau):
        """Le module du spectre du cosinus observé pendant tau : un sinus cardinal centré sur f0."""
        return np.abs(np.sinc((f0 - np.asarray(f)) * tau))

    @staticmethod
    def nombre_points(fe, tau):
        """N, l'entier le plus proche de fe·tau (au moins 2)."""
        return max(2, round(fe * tau))

    @staticmethod
    def echantillons(f0, tau, n):
        """Les instants et les valeurs des n échantillons du morceau [-tau/2, tau/2[."""
        t = -tau / 2 + np.arange(n) * tau / n
        return t, Fenetrage.signal(t, f0)

    @staticmethod
    def transformee(f0, tau, n):
        """La transformée discrète des n échantillons : (fréquences n/tau, raie seule = 1)."""
        _, x = Fenetrage.echantillons(f0, tau, n)
        c = np.abs(np.fft.rfft(x)) * 2 / n
        c[0] /= 2
        if n % 2 == 0:
            c[-1] /= 2
        return np.arange(n // 2 + 1) / tau, c

    @staticmethod
    def image(f0, fe):
        """L'image de f0 repliée dans [0, fe/2] par l'échantillonnage à fe."""
        f = f0 % fe
        return fe - f if f > fe / 2 else f

    def initialiser(self, fig: Figure) -> None:
        fig.set_size_inches(15, 8)
        self.ax1 = fig.add_axes((0.05, 0.63, 0.92, 0.28))
        (self.reel,) = self.ax1.plot([], [], color=BLEU, lw=4, label="réel")
        (self.observe,) = self.ax1.plot([], [], color=MAGENTA, label="reconstitué")
        (self.avant,) = self.ax1.plot([], [], "--", color=MAGENTA)
        (self.apres,) = self.ax1.plot([], [], "--", color=MAGENTA)
        (self.points,) = self.ax1.plot([], [], "ko", ms=6, label="échantillons")
        self.ax1.set(ylim=(-1.2, 1.2), xlabel="$t$ (s)")
        self.ax1.legend(
            loc="lower right", bbox_to_anchor=(1, 1), ncols=3, fontsize=15, frameon=False
        )

        self.ax2 = fig.add_axes((0.05, 0.21, 0.92, 0.29))
        (self.continu,) = self.ax2.plot([], [], color=MAGENTA)
        (self.discret,) = self.ax2.plot([], [], "ko", ms=7, clip_on=False)
        (self.raie,) = self.ax2.plot([], [], "--", color=BLEU, lw=1.5)
        self.ax2.set(ylim=(0, 1.1), xlabel="$f$ (Hz)")

        self.curseur("f0", "$f_0$ (Hz)", 0.5, 20)
        self.curseur("tau", r"$\tau$ (s)", 0.5, 5)
        self.bouton(
            f"Sans fuite\n($f_0\\tau$ = {self.periodes})",
            lambda: self.regler("f0", self.periodes / self.tau),
        )

    def dessiner(self):
        f0, tau, fe = self.f0, self.tau, self.fe
        n = self.nombre_points(fe, tau)
        t = np.linspace(-tau / 2, tau / 2, 1000)  # la fenêtre d'observation
        y = self.signal(t, f0)
        self.reel.set_data(3 * t, self.signal(3 * t, f0))
        self.observe.set_data(t, y)
        self.avant.set_data(t - tau, y)
        self.apres.set_data(t + tau, y)
        self.points.set_data(*self.echantillons(f0, tau, n))
        self.ax1.set_xlim(-tau, tau)
        titre = f"$N = f_e\\tau$ = {n} points, $f_0\\tau$ = {nombre(f0 * tau)} périodes observées"
        fa = self.image(f0, fe)
        if f0 > fe / 2:
            titre += f"\nrepliement : $f_0$ > $f_e/2$, raie à {nombre(fa)} Hz"
        self.ax1.set_title(titre, loc="left", fontsize=15)

        f = np.linspace(0, fe / 2, 4000)
        fn, c = self.transformee(f0, tau, n)
        self.continu.set_data(f, self.spectre(f, fa, tau))
        self.discret.set_data(fn, c)
        self.raie.set_data([fa, fa], [0, 1])
        self.ax2.set_xlim(0, fe / 2)
        return self.reel, self.observe, self.continu, self.discret

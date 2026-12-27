"""Refait les captures de la page d'accueil, sans écran.

    python captures/captures.py              # toutes
    python captures/captures.py PuitsFini    # une ou plusieurs

Chaque capture lance le script de ``scripts/`` tel quel, puis amène l'animation à un
instant et à des réglages parlants, donnés dans ``MISES_EN_PLACE``.
"""

import runpy
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from animphys import Animation

DOSSIER = Path(__file__).parent
SCRIPTS = DOSSIER.parent / "scripts"
LARGEUR = 1000  # pixels


def lancer(script):
    """L'animation que construit un script, sans l'afficher."""
    lancees = []
    run = Animation.run

    def run_sans_ecran(self, montrer=True):
        lancees.append(run(self, montrer=False))
        return lancees[-1]

    rng = np.random.default_rng
    Animation.run = run_sans_ecran
    np.random.default_rng = lambda graine=None: rng(1 if graine is None else graine)
    try:
        runpy.run_path(str(script), run_name="__main__")
    finally:
        Animation.run, np.random.default_rng = run, rng
    return lancees[-1]


def images(nombre):
    """Laisse passer des images."""

    def mettre_en_place(anim):
        anim.en_pause = False
        for _ in range(nombre):
            anim.image()

    return mettre_en_place


def reglages(nombre=0, **valeurs):
    """Déplace des curseurs, puis laisse passer des images."""

    def mettre_en_place(anim):
        for attribut, valeur in valeurs.items():
            anim.regler(attribut, valeur)
        images(nombre)(anim)

    return mettre_en_place


def boltzmann(anim):
    """En accéléré, assez d'échanges pour que la moyenne rejoigne la loi exacte."""
    anim.touche("a")
    images(10)(anim)


def fluctuations(anim):
    """Quelques secondes sur chaque N, pour aligner les points sur 1/√N."""
    for log_N in range(5):
        reglages(80, log_N=log_N)(anim)


def coin_superpose(anim):
    """Des incidences de -20° à 20° superposées : les franges restent près des miroirs."""
    anim.regler("incidence", -20)
    anim.touche("s")
    for incidence in np.linspace(-20, 20, 21):
        anim.regler("incidence", incidence)


MISES_EN_PLACE = {
    "AnneauTigeTournante": images(400),
    "AtmosphereIsotherme": images(150),
    "Boltzmann": boltzmann,
    "Brownien": images(800),
    "DeuxNiveaux": reglages(T=0.83),
    "DiffusionBoite": images(25),
    "DipoleOscillant": images(110),
    "EffetTunnel": reglages(150, largeur=1.5),
    "Fenetrage": reglages(f0=5.25),
    "Fluctuations": fluctuations,
    "GazDiatomique": reglages(log_T=3),
    "GuideOndes": images(20),
    "LocalisationCoinAir": coin_superpose,
    "MichelsonCoinAir": images(0),
    "MichelsonLameAir": reglages(epaisseur=0.1),
    "OndeProgressive": images(330),
    "OndeStationnaire": reglages(12, reflexion=1.0),
    "PaquetDispersif": images(200),
    "PaquetLibre": reglages(250, delta_x=0.6),
    "PaquetSuperposition": images(150),
    "Polarisation3D": reglages(20, dephasage=np.pi / 2),
    "PuitsFini": reglages(E=1.9),
    "PuitsInfini": images(45),
    "RayonnementCharge": images(200),
    "ReflexionConducteur": images(15),
    "TemperatureContact": images(100),
    "TroisElectrodes": reglages(U=1.0),
    "YoungLumiereBlanche": images(0),
}


def capturer(nom):
    anim = lancer(next(SCRIPTS.glob(f"*/{nom}.py")))
    MISES_EN_PLACE.get(nom, images(40))(anim)
    if not anim.anime:
        anim._dessin()
    fichier = DOSSIER / f"{nom}.png"
    anim.fig.savefig(fichier, dpi=LARGEUR / anim.fig.get_size_inches()[0])
    plt.close("all")
    return fichier


if __name__ == "__main__":
    for nom in sys.argv[1:] or sorted(script.stem for script in SCRIPTS.glob("*/*.py")):
        fichier = capturer(nom)
        print(f"{nom} : {fichier.stat().st_size / 1000:.0f} ko")

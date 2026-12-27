from types import SimpleNamespace

import numpy as np
import pytest

from animphys import Animation, Film, Interactif, Trace


class Compteur(Animation):
    """Une animation minimale : un compteur de pas, une courbe."""

    def __init__(self, **options):
        self.vitesse = 2.0
        super().__init__(**options)

    def demarrer(self):
        self.pas = 0

    def initialiser(self, fig):
        ax = fig.add_subplot()
        (self.ligne,) = ax.plot([], [])
        self.curseur("vitesse", "vitesse", 0, 10)
        self.horloge(ax)

    def avancer(self, dt):
        self.pas += 1

    def dessiner(self):
        self.ligne.set_data([0, self.pas], [0, self.vitesse])
        return (self.ligne,)

    def touche(self, cle):
        if cle == "up":
            self.vitesse += 1
            return True
        return False


def touche(cle):
    return SimpleNamespace(key=cle)


@pytest.fixture
def compteur():
    return Compteur(dt=0.5, pas_par_image=3).run(montrer=False)


class TestAnimation:
    def test_image_avance_de_pas_par_image_pas(self, compteur):
        compteur.image()
        assert (compteur.pas, compteur.t) == (3, 1.5)

    def test_duree_arrete_les_pas(self):
        anim = Compteur(dt=1, pas_par_image=4, duree=6).run(montrer=False)
        anim.image()
        anim.image()
        assert (anim.pas, anim.fini) == (6, True)

    def test_boucle_repart_du_debut(self):
        anim = Compteur(dt=1, pas_par_image=4, duree=4, boucle=True).run(montrer=False)
        anim.image()
        assert (anim.pas, anim.t) == (0, 0.0)

    def test_r_revient_a_l_etat_initial(self, compteur):
        compteur.image()
        compteur._touche(touche("r"))
        assert (compteur.pas, compteur.t) == (0, 0.0)

    @pytest.mark.parametrize(("cle", "attendu"), [("+", 6), ("-", 1)])
    def test_plus_et_moins_changent_pas_par_image(self, compteur, cle, attendu):
        compteur._touche(touche(cle))
        assert compteur.pas_par_image == attendu

    def test_moins_garde_au_moins_un_pas(self, compteur):
        for _ in range(5):
            compteur._touche(touche("-"))
        assert compteur.pas_par_image == 1

    def test_espace_met_en_pause(self, compteur):
        compteur._touche(touche(" "))
        assert compteur.en_pause

    def test_touche_propre_a_la_sous_classe(self, compteur):
        compteur._touche(touche("up"))
        assert compteur.vitesse == 3.0

    def test_curseur_regle_l_attribut(self, compteur):
        compteur._sliders[0].set_val(7.5)
        assert compteur.vitesse == 7.5

    def test_horloge_ecrit_l_instant(self, compteur):
        compteur.image()
        texte, _ = compteur._horloges[0]
        assert texte.get_text() == "$t = 1{,}50$"


class TestFilm:
    @pytest.fixture
    def film(self):
        x = np.linspace(0, 1, 5)
        return Film(x, [x * n for n in range(4)], temps=[0, 10, 20, 30]).run(montrer=False)

    def test_film_passe_une_courbe_par_image(self, film):
        film.image()
        film.image()
        assert np.allclose(film.courbe.get_ydata(), 2 * film.x)

    def test_film_s_arrete_a_la_derniere_courbe(self, film):
        for _ in range(10):
            film.image()
        assert film.numero == 3

    def test_film_affiche_l_instant_de_la_courbe(self, film):
        film.image()
        assert film.texte.get_text() == "$t = 10$"

    def test_film_refuse_des_profils_de_mauvaise_taille(self):
        with pytest.raises(ValueError):
            Film([0, 1, 2], [[0, 1]])


class TestTrace:
    @pytest.fixture
    def trace(self):
        chemins = [([0, 1, 2], [0, 1, 0]), ([0, -1], [0, -1])]
        return Trace(chemins).run(montrer=False)

    def test_trace_ajoute_un_point_par_image(self, trace):
        trace.image()
        assert len(trace.lignes[0].get_xdata()) == 2

    def test_trace_passe_au_chemin_suivant(self, trace):
        for _ in range(3):
            trace.image()
        assert trace.chemin == 1

    def test_trace_s_arrete_au_bout_du_dernier_chemin(self, trace):
        for _ in range(10):
            trace.image()
        assert trace.fini


class Reglage(Interactif):
    def __init__(self):
        self.a = 1.0
        self.dessins = 0
        super().__init__()

    def initialiser(self, fig):
        (self.ligne,) = fig.add_subplot().plot([], [])
        self.curseur("a", "a", 0, 5)

    def dessiner(self):
        self.dessins += 1
        self.ligne.set_data([0, 1], [0, self.a])
        return (self.ligne,)


class TestInteractif:
    def test_interactif_n_a_pas_de_film(self):
        assert Reglage().run(montrer=False)._film is None

    def test_un_reglage_redessine(self):
        figure = Reglage().run(montrer=False)
        figure._sliders[0].set_val(3)
        assert (figure.dessins, figure.ligne.get_ydata()[1]) == (2, 3)


class _AxesDecimaux(Animation):
    def __init__(self):
        self.a = 1.5
        super().__init__(dt=0.25)

    def initialiser(self, fig):
        self.ax = fig.add_subplot()
        self.ax.set(xlim=(0, 1), ylim=(1, 1000), yscale="log")
        self.texte = self.horloge(self.ax, "$t = {t:.2f}$ s, soit {t:.2f} s")
        self.curseur("a", "a", 0, 2)


class TestVirgules:
    def test_les_graduations_l_horloge_et_le_curseur_ont_une_virgule(self):
        anim = _AxesDecimaux().run(montrer=False)
        anim.image()
        anim.fig.canvas.draw()
        etiquettes = [t.get_text() for t in anim.ax.get_xticklabels()]
        assert "0,2" in etiquettes
        assert not any("." in e for e in etiquettes)
        assert anim.texte.get_text() == "$t = 0{,}25$ s, soit 0,25 s"
        assert "1{,}5" in anim._slider_de["a"].valtext.get_text()
        anim._slider_de["a"].set_val(0.7)
        assert "0{,}7" in anim._slider_de["a"].valtext.get_text()

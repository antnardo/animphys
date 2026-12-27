"""Le fenêtrage d'un signal : N échantillons, N/2 fréquences, bouton « sans fuite »."""

import numpy as np
import pytest

from animphys.signal import Fenetrage


def test_les_curseurs_et_le_bouton_marchent():
    figure = Fenetrage().run(montrer=False)
    assert figure._film is None
    assert "fe" not in figure._slider_de  # fe est un paramètre du script
    assert figure.fe == 50 and figure.fe > 2 * 20  # au-dessus de 2 f0 sur tout le curseur
    assert "100 points" in figure.ax1.get_title("left")
    figure._slider_de["tau"].set_val(2.5)
    figure._slider_de["f0"].set_val(3.3)
    assert (figure.f0, figure.tau) == (3.3, 2.5)
    titre = figure.ax1.get_title("left")
    assert "125 points" in titre and "8,25" in titre
    assert len(figure.points.get_xdata()) == 125
    xs, _ = figure.discret.get_data()
    assert len(xs) == 125 // 2 + 1
    assert figure.ax2.get_xlim() == (0, 25)  # [0, fe/2], quel que soit tau
    figure._slider_de["tau"].set_val(0.7)
    assert figure.ax2.get_xlim() == (0, 25)
    figure._boutons[0].action()
    assert figure.f0 == pytest.approx(10 / 0.7)
    assert "10,00" in figure.ax1.get_title("left")
    assert "repliement" not in figure.ax1.get_title("left")


def test_la_transformee_discrete_ne_voit_qu_une_raie_sans_fuite():
    """f0·tau entier : un seul point non nul, de valeur 1, à f0."""
    figure = Fenetrage().run(montrer=False)
    for tau in (0.7, 2.0, 4.0):
        figure._slider_de["tau"].set_val(tau)
        figure._boutons[0].action()
        n = Fenetrage.nombre_points(figure.fe, tau)
        fn, c = Fenetrage.transformee(figure.f0, tau, n)
        assert len(fn) == n // 2 + 1
        assert np.sum(c > 1e-9) == 1
        assert c.max() == pytest.approx(1)
        assert fn[np.argmax(c)] == pytest.approx(figure.f0)


def test_avec_fuite_la_raie_s_etale():
    fn, c = Fenetrage.transformee(5.25, 2.0, 80)
    assert np.sum(c > 1e-3) > 5
    assert fn[-1] == pytest.approx(20)  # fe/2


def test_la_transformee_suit_le_sinus_cardinal_loin_des_bords():
    f0, tau, n = 10.3, 4.0, 160
    fn, c = Fenetrage.transformee(f0, tau, n)
    milieu = (fn > 5) & (fn < 15)
    assert np.allclose(c[milieu], Fenetrage.spectre(fn, f0, tau)[milieu], atol=0.05)


def test_le_repliement():
    assert Fenetrage.image(5.0, 40) == 5.0
    assert Fenetrage.image(30.0, 40) == pytest.approx(10.0)
    fn, c = Fenetrage.transformee(13.0, 2.0, 20)  # fe = 10 : f0 repliée sur 3 Hz
    assert fn[np.argmax(c)] == pytest.approx(3.0)
    figure = Fenetrage(frequence=19.0, echantillonnage=30).run(montrer=False)
    assert "repliement" in figure.ax1.get_title("left")
    assert figure.raie.get_xdata()[0] == pytest.approx(11.0)

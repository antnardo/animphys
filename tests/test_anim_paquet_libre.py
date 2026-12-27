"""Le paquet libre gaussien : la solution exacte, puis la figure à un curseur."""

import numpy as np
import pytest

from animphys.calculs.constantes import HBAR, M_E
from animphys.calculs.libre import GaussienneLibre
from animphys.calculs.schrodinger import Schrodinger
from animphys.quantique import PaquetLibre

X = np.linspace(-60, 80, 14001)
DX = X[1] - X[0]
INSTANTS = [(0.4, 0.0), (0.4, 20.0), (1.0, 0.0), (1.0, 20.0), (2.0, 20.0)]


def moments(densite, x=X):
    pas = x[1] - x[0]
    moyenne = np.sum(x * densite) * pas
    return np.sum(densite) * pas, moyenne, np.sqrt(np.sum((x - moyenne) ** 2 * densite) * pas)


class TestGaussienneLibre:
    @pytest.mark.parametrize(("delta_x", "t"), INSTANTS)
    def test_norme_position_moyenne_et_largeur(self, delta_x, t):
        g = GaussienneLibre(delta_x, 5.0)
        attendu = (1, HBAR * 5.0 / M_E * t, g.largeur(t))
        assert moments(np.abs(g.psi(X, t)) ** 2) == pytest.approx(attendu, rel=1e-6, abs=1e-6)

    @pytest.mark.parametrize(("delta_x", "t"), INSTANTS)
    def test_la_densite_en_p_est_celle_de_la_transformee_de_fourier(self, delta_x, t):
        """|φ(p)|² ne dépend pas du temps, et c'est bien le spectre de Ψ(x, t)."""
        g = GaussienneLibre(delta_x, 5.0)
        p = np.linspace(0, 10, 21)
        phi = np.exp(-1j * np.outer(p, X)) @ g.psi(X, t) * DX / np.sqrt(2 * np.pi)
        assert np.abs(phi) ** 2 == pytest.approx(g.densite_p(p), abs=1e-8)

    def test_delta_p_est_l_ecart_type_de_la_densite_en_p(self):
        g = GaussienneLibre(0.7, 5.0)
        p = np.linspace(-5, 15, 4001)
        assert moments(g.densite_p(p), p) == pytest.approx((1, 5.0, g.delta_p))

    def test_l_inegalite_de_heisenberg_est_saturee_a_t_nul_seulement(self):
        g = GaussienneLibre(0.4, 5.0)
        assert g.largeur(0) * g.delta_p == pytest.approx(0.5)
        assert g.largeur(5) * g.delta_p > 0.5

    def test_la_largeur_est_multipliee_par_racine_de_deux_au_temps_tau(self):
        """Une poussière : m = 1e-15 kg, Δ = 1 µm, τ = 2mΔ²/ħ = 2e7 s."""
        g = GaussienneLibre(1e-6, 0.0, m=1e-15, hbar=1.0546e-34)
        assert g.tau == pytest.approx(1.9e7, rel=0.01)
        assert g.largeur(g.tau) == pytest.approx(np.sqrt(2) * 1e-6)

    def test_elle_coincide_avec_l_integration_numerique(self):
        g = GaussienneLibre(0.6, 5.0)
        x = np.linspace(-40, 60, 4096, endpoint=False)
        S = Schrodinger(x, g.psi(x), np.zeros_like(x), hbar=HBAR, m=M_E)
        S.time_step(0.01, 1000)
        assert np.max(np.abs(S.psi_x - g.psi(x, 10.0))) < 1e-6


class TestPaquetLibre:
    def test_elle_s_ouvre_en_pause_a_t_nul(self):
        anim = PaquetLibre().run(montrer=False)
        anim.image()
        assert anim.t == 0 and anim.invite.get_visible()

    def test_a_t_nul_le_point_reste_sur_l_hyperbole_quand_le_curseur_bouge(self):
        anim = PaquetLibre().run(montrer=False)
        assert list(anim._slider_de) == ["delta_x"]
        for dx in (0.4, 0.93, 2.0):
            anim._slider_de["delta_x"].set_val(dx)
            (x,), (p,) = anim.point.get_data()
            assert (x, x * p) == pytest.approx((dx, 0.5))
            assert "\\hbar/2" in anim.produit.get_text() and "0,50" in anim.produit.get_text()

    def test_le_temps_lance_le_point_part_vers_la_droite(self):
        anim = PaquetLibre(delta_x=0.4).run(montrer=False)
        anim.basculer_pause()
        for _ in range(100):
            anim.image()
        (x,), (p,) = anim.point.get_data()
        assert anim.t == pytest.approx(4.0) and p == pytest.approx(1.25)
        assert x == pytest.approx(anim.paquet.largeur(4.0))
        assert ">" in anim.produit.get_text() and not anim.invite.get_visible()

    def test_le_curseur_ne_change_pas_l_instant(self):
        anim = PaquetLibre().run(montrer=False)
        anim.basculer_pause()
        anim.image()
        anim._slider_de["delta_x"].set_val(0.5)
        assert anim.t == pytest.approx(0.04)

"""Les animations de chaque domaine : elles se construisent et avancent."""

from itertools import pairwise

import numpy as np
import pytest

from animphys.ondes import OndeProgressive, OndeStationnaire, Polarisation
from animphys.phystat import SolideEinstein
from animphys.quantique import PuitsInfini, Tunnel


@pytest.mark.parametrize(
    "fabrique",
    [
        lambda: OndeProgressive(forme="sinus"),
        lambda: Polarisation(),
        lambda: OndeStationnaire(),
        lambda: OndeStationnaire(reflexion=0.5, composantes=False),
        lambda: PuitsInfini([1, 1], [0, 0]),
        lambda: Tunnel(),
        lambda: SolideEinstein(),
    ],
)
def test_une_animation_avance_sans_erreur(fabrique):
    anim = fabrique().run(montrer=False)
    for _ in range(3):
        anim.image()
    assert anim.t > 0


class TestOndeProgressive:
    def test_le_point_noir_suit_l_onde(self):
        """En x = ωt/k, l'argument de la gaussienne vaut -1 à tout instant."""
        onde = OndeProgressive(forme="gaussienne").run(montrer=False)
        onde.t = 0.5
        assert onde.onde(onde.w * onde.t / onde.k) == pytest.approx(onde.A * np.exp(-0.5))


class TestPolarisation:
    def test_rectiligne_par_defaut(self):
        """Ez/Ey reste constant le long de x : E garde sa direction."""
        pola = Polarisation().run(montrer=False)
        pola.t = 0.3
        (Ey, Ez), _ = pola.champs(pola.x)
        assert Ez == pytest.approx(Ey)

    def test_circulaire_au_reglage(self):
        pola = Polarisation().run(montrer=False)
        pola.dephasage = np.pi / 2
        (Ey, Ez), _ = pola.champs(pola.x)
        assert Ey**2 + Ez**2 == pytest.approx(np.ones_like(Ey))


class TestOndeStationnaire:
    def test_les_noeuds_sont_immobiles_et_les_ventres_a_2A(self):
        onde = OndeStationnaire(amplitude=1.5).run(montrer=False)
        for t in (0.1, 0.37, 0.8):
            onde.t = t
            assert onde.ondes(onde.x_noeuds)[2] == pytest.approx(0, abs=1e-12)
        assert onde.enveloppe(onde.x_ventres) == pytest.approx(3.0)

    def test_reflexion_partielle_les_noeuds_vibrent(self):
        onde = OndeStationnaire(reflexion=0.5).run(montrer=False)
        assert onde.enveloppe(onde.x_noeuds) == pytest.approx(0.5)
        assert onde.enveloppe(onde.x_ventres) == pytest.approx(1.5)
        onde.image()
        assert "= 1,50 $A$" in onde.amplitudes.get_text()
        assert "= 0,50 $A$" in onde.amplitudes.get_text()


class TestPuitsInfini:
    def test_la_superposition_reste_normee(self):
        puits = PuitsInfini([1, 2, 0, 3], [0, 1, 2, 3]).run(montrer=False)
        puits.t = 1.7
        x = np.linspace(0, puits.L, 4001)
        norme = np.trapezoid(np.abs(puits.psi(x)) ** 2, x)
        assert norme == pytest.approx(1, rel=1e-3)

    def test_chaque_niveau_porte_sa_probabilite(self):
        puits = PuitsInfini([1, 1, 0, 3], [0, 0, 0, 0]).run(montrer=False)
        assert [texte.get_text() for texte in puits.fig.axes[0].texts] == [
            "9 %", "9 %", "0 %", "82 %",
        ]  # fmt: skip


class TestTunnel:
    def test_la_norme_se_conserve(self):
        tunnel = Tunnel().run(montrer=False)
        for _ in range(5):
            tunnel.image()
        assert tunnel.S.norme() == pytest.approx(1, rel=1e-6)

    def test_le_curseur_elargit_la_barriere_et_relance_le_paquet(self):
        tunnel = Tunnel().run(montrer=False)
        tunnel.image()
        mailles = []
        for largeur in (0.5, 1.0, 1.5, 3.0):
            tunnel.regler("largeur", largeur)
            assert tunnel.t == 0
            mailles.append(np.sum(np.isclose(tunnel.S.V_x, tunnel.V0)))
        assert mailles == [2, 4, 6, 12]  # la largeur calculée suit celle du curseur

    def test_la_transmission_decroit_avec_la_largeur(self):
        transmis = []
        for largeur in (1, 2, 3):
            tunnel = Tunnel(largeur=largeur)
            tunnel.demarrer()
            S = tunnel.S
            S.time_step(0.02, 4000)
            transmis.append(np.sum(np.abs(S.psi_x[S.x > tunnel.a]) ** 2) * S.dx)
        # théorie : 1/(1 + sh²(κa)/(4e(1 - e))), moyennée sur les énergies du paquet
        assert transmis == pytest.approx([0.381, 0.0711, 0.0122], rel=0.03)


class TestSolideEinstein:
    def test_un_echange_conserve_l_energie(self):
        solide = SolideEinstein(N=18, quanta=2).run(montrer=False)
        for _ in range(10):
            solide.image()
        assert solide.energies.sum() == 36

    def test_la_fleche_haut_ajoute_des_quanta(self):
        solide = SolideEinstein(N=18, quanta=2).run(montrer=False)
        solide.touche("up")
        assert solide.energies.sum() == 36 + 9


class TestEchellesFixes:
    """Les échelles ne changent pas en route : rien ne doit en sortir."""

    @pytest.mark.parametrize("largeur", [0.5, 8])
    def test_le_paquet_qui_se_reflechit_tient_dans_la_figure_du_tunnel(self, largeur):
        tunnel = Tunnel(largeur=largeur).run(montrer=False)
        haut = tunnel.courbe.axes.get_ylim()[1]
        while tunnel.t < 80:
            tunnel.S.time_step(0.02, 25)
            tunnel.t += 0.5
            assert np.max(np.abs(tunnel.S.psi_x)) < haut


def test_le_bandeau_ne_se_chevauche_pas():
    anim = OndeStationnaire().run(montrer=False)
    widgets = [*anim._widgets_boutons, *anim._sliders[::-1]]
    cadres = [w.ax.get_position() for w in widgets]
    assert all(a.x1 < b.x0 for a, b in pairwise(cadres))
    assert cadres[-1].x1 < 1

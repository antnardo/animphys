"""Le montage à trois électrodes : le point de fonctionnement, et la figure à un curseur."""

import numpy as np
import pytest

from animphys.electrochimie import (
    OXYDATION_EAU,
    OXYDATION_FER,
    REDUCTION_EAU,
    REDUCTION_FER,
    Electrode,
    TroisElectrodes,
    nombre,
    point_de_fonctionnement,
)

ET, CE = Electrode(1.0), Electrode(2.0)
TENSIONS = np.linspace(-1.85, 1.85, 75)


class TestElectrode:
    def test_le_courant_est_nul_au_potentiel_d_equilibre(self):
        assert ET.courant(0.77) == pytest.approx(0, abs=1e-12)

    def test_la_courbe_est_strictement_croissante(self):
        assert np.all(np.diff(ET.courant(np.linspace(-0.3, 1.9, 400))) > 0)

    def test_le_couple_du_fer_plafonne_aux_paliers(self):
        assert CE.fer([-3.0, 4.0]) == pytest.approx([-4.0, 4.0])

    def test_un_faible_ecart_donne_la_pente_de_butler_volmer(self):
        """di/dE = i0 F/RT, freinée par la diffusion d'un facteur 1 + 2 i0/iL."""
        pente = (ET.fer(0.77 + 1e-5) - ET.fer(0.77 - 1e-5)) / 2e-5
        assert pente == pytest.approx(0.3 * 38.92 / (1 + 2 * 0.3 / 2), rel=1e-3)

    def test_le_fer_verifie_butler_volmer_aux_concentrations_de_surface(self):
        E = np.linspace(0.3, 1.3, 11)
        i, x = ET.fer(E), 38.9217 * (E - 0.77) / 2
        implicite = 0.3 * ((1 - i / 2) * np.exp(x) - (1 + i / 2) * np.exp(-x))
        assert i == pytest.approx(implicite, abs=1e-3)

    @pytest.mark.parametrize(("E", "i"), [(1.73, 1.0), (-0.10, -1.0), (1.23, 0.0), (0.0, 0.0)])
    def test_le_mur_du_solvant_part_de_l_equilibre_et_vaut_1_mA_a_la_surtension(self, E, i):
        assert ET.eau(E) == pytest.approx(i)


class TestPointDeFonctionnement:
    def test_sans_tension_pas_de_courant(self):
        p = point_de_fonctionnement(ET, CE, 0.0)
        assert (p.i, p.E, p.E_CE) == pytest.approx((0, 0.77, 0.77))

    @pytest.mark.parametrize("r", [0.0, 50.0])
    @pytest.mark.parametrize("U", TENSIONS[::6])
    def test_les_courants_sont_opposes_et_la_loi_des_mailles_verifiee(self, U, r):
        p = point_de_fonctionnement(ET, CE, U, r)
        assert ET.courant(p.E) == pytest.approx(p.i)
        assert CE.courant(p.E_CE) == pytest.approx(-p.i, abs=1e-8)
        assert p.E - p.E_CE + r * p.i * 1e-3 == pytest.approx(U)

    def test_le_courant_croit_avec_la_tension_et_a_son_signe(self):
        i = np.array([point_de_fonctionnement(ET, CE, U).i for U in TENSIONS])
        assert np.all(np.diff(i) > 0)
        assert np.all(
            np.sign(i[np.abs(TENSIONS) > 1e-9]) == np.sign(TENSIONS[np.abs(TENSIONS) > 1e-9])
        )

    def test_sur_le_palier_c_est_l_electrode_de_travail_qui_limite(self):
        assert point_de_fonctionnement(ET, CE, 0.7).i == pytest.approx(2.0, rel=0.01)

    def test_deux_electrodes_identiques_se_partagent_la_tension(self):
        p = point_de_fonctionnement(ET, ET, 0.2)
        assert pytest.approx([0.87, 0.67]) == [p.E, p.E_CE]

    def test_une_grande_resistance_impose_le_courant(self):
        """r très grande : i tend vers U/r."""
        assert point_de_fonctionnement(ET, CE, 1.0, 1e6).i == pytest.approx(1e-3, rel=0.01)

    def test_des_potentiels_d_abandon_differents(self):
        p = point_de_fonctionnement(ET, Electrode(E_fer=0.5), 0.0)
        assert pytest.approx(p.E_CE) == p.E
        assert 0.5 < p.E < 0.77
        assert p.i < 0


class TestTroisElectrodes:
    def test_un_seul_curseur_et_le_point_le_suit(self):
        figure = TroisElectrodes().run(montrer=False)
        assert list(figure._slider_de) == ["U"] and not figure._boutons
        figure._slider_de["U"].set_val(1.0)
        travail, contre = figure.courbes.points
        assert travail.get_ydata()[0] == pytest.approx(-contre.get_ydata()[0])
        assert travail.get_xdata()[0] - contre.get_xdata()[0] == pytest.approx(1.0)

    @pytest.mark.parametrize(
        ("U", "roles", "reactions"),
        [
            (-0.4, ("ET : CATHODE", "CE : ANODE"), (REDUCTION_FER, OXYDATION_FER)),
            (0.0, ("ET : équilibre", "CE : équilibre"), ("", "")),
            (0.4, ("ET : ANODE", "CE : CATHODE"), (OXYDATION_FER, REDUCTION_FER)),
            (1.85, ("ET : ANODE", "CE : CATHODE"), (OXYDATION_EAU, REDUCTION_EAU)),
        ],
    )
    def test_l_affichage_dit_le_role_et_la_reaction(self, U, roles, reactions):
        figure = TroisElectrodes(tension=U).run(montrer=False)
        bilans = figure.montage.bilans
        assert tuple(titre.get_text() for titre, _ in bilans) == roles
        for (_, texte), reaction in zip(bilans, reactions, strict=True):
            assert reaction in texte.get_text()

    def test_les_points_restent_dans_le_cadre_sur_toute_la_course(self):
        figure = TroisElectrodes(tension=TroisElectrodes.U_MAX).run(montrer=False)
        assert abs(figure.point.i) < figure.courbes.I_MAX


def test_les_nombres_s_ecrivent_a_la_francaise():
    assert [nombre(x) for x in (1.2, -0.35, -0.001)] == ["+1,20", "−0,35", "0,00"]

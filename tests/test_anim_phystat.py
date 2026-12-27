"""Les figures de physique statistique à un curseur, et leurs lois exactes."""

import numpy as np
import pytest

from animphys.calculs import atmosphere, deux_niveaux, fluctuations
from animphys.calculs.diatomique import GAZ
from animphys.phystat import (
    AtmosphereIsotherme,
    DeuxNiveaux,
    Fluctuations,
    GazDiatomique,
    MarcheAleatoire,
)


class TestLoisDeuxNiveaux:
    T = np.linspace(0.05, 20, 400)

    def test_les_populations_suivent_le_facteur_de_boltzmann(self):
        p1, p2 = deux_niveaux.populations(self.T)
        assert p1 + p2 == pytest.approx(1)
        assert p2 / p1 == pytest.approx(np.exp(-2 / self.T))
        assert np.all(p2 < 0.5)

    def test_l_energie_est_la_moyenne_sur_les_niveaux(self):
        p1, p2 = deux_niveaux.populations(self.T)
        assert deux_niveaux.energie(self.T) == pytest.approx(p2 - p1)

    def test_la_capacite_est_la_derivee_de_l_energie_et_la_variance(self):
        h = 1e-5
        derivee = (deux_niveaux.energie(self.T + h) - deux_niveaux.energie(self.T - h)) / (2 * h)
        assert deux_niveaux.capacite(self.T) == pytest.approx(derivee, abs=1e-8)
        variance = 1 - deux_niveaux.energie(self.T) ** 2
        assert deux_niveaux.capacite(self.T) * self.T**2 == pytest.approx(variance)

    def test_le_maximum_de_la_capacite(self):
        """0,83 T0 avec T0 = ε/kB, soit 0,42 ΔE/kB puisque ΔE = 2ε."""
        T = np.linspace(0.5, 1.5, 100001)
        assert T[np.argmax(deux_niveaux.capacite(T))] == pytest.approx(
            deux_niveaux.T_SCHOTTKY, abs=2e-5
        )
        assert pytest.approx(0.8336, abs=1e-4) == deux_niveaux.T_SCHOTTKY
        assert pytest.approx(0.417, abs=1e-3) == deux_niveaux.T_SCHOTTKY / 2
        assert deux_niveaux.capacite(deux_niveaux.T_SCHOTTKY) == pytest.approx(0.439, abs=1e-3)

    def test_les_limites(self):
        assert deux_niveaux.energie(0.01) == pytest.approx(-1)
        assert deux_niveaux.energie(1e4) == pytest.approx(0, abs=1e-3)
        assert deux_niveaux.capacite(np.array([0.05, 1e3])) == pytest.approx([0, 0], abs=1e-5)


class TestDeuxNiveaux:
    def test_un_seul_curseur(self):
        assert list(DeuxNiveaux().run(montrer=False)._slider_de) == ["T"]

    @pytest.mark.parametrize(("T", "excitees"), [(0.05, 0), (0.83, 3), (5.0, 16)])
    def test_les_particules_suivent_les_populations(self, T, excitees):
        figure = DeuxNiveaux(N=40).run(montrer=False)
        figure._slider_de["T"].set_val(T)
        y = figure.particules.get_offsets()[:, 1]
        assert len(y) == 40 and np.count_nonzero(y > 1) == excitees

    def test_la_tangente_a_pour_pente_la_capacite(self):
        figure = DeuxNiveaux().run(montrer=False)
        figure._slider_de["T"].set_val(1.7)
        x, y = figure.tangente.get_data()
        assert np.ptp(y) / np.ptp(x) == pytest.approx(float(deux_niveaux.capacite(1.7)))
        assert figure.points[3].get_ydata()[0] == pytest.approx(float(deux_niveaux.capacite(1.7)))


class TestAtmosphere:
    def test_les_hauteurs_d_echelle(self):
        """8,0 km pour l'air à 273 K, une cinquantaine de µm pour les grains."""
        assert atmosphere.echelle_gaz(273) == pytest.approx(7.98e3, rel=1e-3)
        assert atmosphere.echelle_grains(0.212e-6) == pytest.approx(50.0e-6, rel=5e-3)

    def test_perrin_retrouve_l_ordre_de_grandeur_d_avogadro(self):
        """Il annonce 70,5·10²² ; l'ajustement des quatre comptages en donne 71."""
        assert atmosphere.PERRIN.avogadro == pytest.approx(7.05e23, rel=0.02)

    @pytest.mark.parametrize("H", [0.1, 0.4, 2.0])
    def test_les_chocs_etablissent_la_loi_de_boltzmann(self, H):
        """⟨z⟩ = H − h/(e^(h/H) − 1), sans que la loi ait été imposée aux particules."""
        rng = np.random.default_rng(1)
        z = rng.uniform(size=20000)
        for _ in range(3000):
            z = atmosphere.pas_brownien(z, H, 1, 0.02, rng)
        assert z.mean() == pytest.approx(H - 1 / np.expm1(1 / H), abs=0.01)


class TestAtmosphereIsotherme:
    @pytest.mark.parametrize("perrin", [False, True])
    def test_les_barres_rejoignent_la_loi(self, perrin):
        anim = AtmosphereIsotherme(perrin=perrin, N=20000)
        anim.rng = np.random.default_rng(1)
        anim.run(montrer=False)
        for _ in range(100):
            anim.image()
        loi = np.exp(-anim.altitudes * anim.hauteur / anim.H)
        assert anim.profil() == pytest.approx(loi, abs=0.08)

    def test_un_seul_curseur_visible_par_situation(self):
        anim = AtmosphereIsotherme().run(montrer=False)
        visibles = lambda: [a for a, s in anim._slider_de.items() if s.ax.get_visible()]  # noqa: E731
        assert visibles() == ["T"]
        anim.basculer()
        assert visibles() == ["rayon"]

    def test_les_comptages_de_perrin_seulement_a_son_rayon(self):
        anim = AtmosphereIsotherme(perrin=True).run(montrer=False)
        assert anim.mesures.get_visible()
        anim._slider_de["rayon"].set_val(0.3)
        assert not anim.mesures.get_visible()
        anim._slider_de["rayon"].set_val(0.212)
        assert anim.mesures.get_visible()


class TestFluctuations:
    def test_une_particule_a_une_energie_d_ecart_type_egal_a_sa_moyenne(self):
        energies = fluctuations.tirer_energies(200000, np.random.default_rng(1))
        assert energies.mean() == pytest.approx(1, rel=0.01)
        assert fluctuations.ecart_relatif(energies) == pytest.approx(1, rel=0.01)

    def test_l_ecart_type_relatif_suit_1_sur_racine_de_N(self):
        anim = Fluctuations(N=1)
        anim.rng = np.random.default_rng(1)
        anim.run(montrer=False)
        for log_N in (0, 1, 2, 3, 4):
            anim._slider_de["log_N"].set_val(log_N)
            for _ in range(500):
                anim.avancer(1)
        ecarts = anim.ecarts()
        N = np.array(list(ecarts))
        assert list(N) == [1, 10, 100, 1000, 10000]
        assert np.array(list(ecarts.values())) * np.sqrt(N) == pytest.approx(1, rel=0.12)
        pente = np.polyfit(np.log(N), np.log(list(ecarts.values())), 1)[0]
        assert pente == pytest.approx(-0.5, abs=0.02)

    def test_un_N_trop_peu_mesure_n_a_pas_de_point(self):
        anim = Fluctuations(N=10).run(montrer=False)
        for _ in range(5):
            anim.image()
        assert anim.ecarts() == {} and len(anim.actuel.get_xdata()) == 0

    def test_le_curseur_retire_les_particules_meme_en_pause(self):
        anim = Fluctuations(N=10).run(montrer=False)
        anim._slider_de["log_N"].set_val(0.5)
        assert len(anim.energies) == anim.N == 3


class TestMarcheAleatoire:
    """Trois pas à droite, puis trois pas en haut : r² = 9."""

    @pytest.fixture
    def anim(self):
        marches = [([0, 1, 2, 3], [0, 0, 0, 0]), ([0, 0, 0, 0], [0, 1, 2, 3])]
        return MarcheAleatoire(marches, [0, 1, 2, 3], 1000).run(montrer=False)

    def test_r2_suit_la_marche_en_cours(self, anim):
        anim.avancer(1)
        anim.dessiner()
        assert list(anim.courbes[0].get_ydata()) == [0, 1]
        assert list(anim.courbes[0].get_xdata()) == [0, 1]
        assert len(anim.courbes[1].get_xdata()) == 0

    def test_la_moyenne_vient_apres_les_marches_puis_tout_s_arrete(self, anim):
        for _ in range(8):  # 3 pas, le passage à la seconde marche, 3 pas, un point
            anim.avancer(1)
            anim.dessiner()
        assert list(anim.courbes[1].get_ydata()) == [0, 1, 4, 9]
        assert len(anim.courbes[-1].get_ydata()) == 1 and not anim.fini
        for _ in range(4):
            anim.avancer(1)
            anim.dessiner()
        assert list(anim.courbes[-1].get_ydata()) == [0, 1, 2, 3] and anim.fini

    def test_r_efface_tout(self, anim):
        for _ in range(12):
            anim.avancer(1)
            anim.dessiner()
        anim.recommencer()
        assert all(len(c.get_xdata()) <= 1 for c in anim.courbes) and not anim.fini


class TestLoisDiatomique:
    T = np.array([70, 100, 150, 200, 300, 500, 900])

    @pytest.mark.parametrize(
        ("gaz", "mesures"),
        [
            ("H2", [1.546, 1.715, 2.053, 2.281, 2.470, 2.519, 2.597]),
            ("N2", [2.5, 2.5, 2.5, 2.5, 2.503, 2.558, 2.860]),
            ("CO", [2.5, 2.5, 2.5, 2.5, 2.505, 2.583, 2.918]),
        ],
    )
    def test_les_valeurs_de_coolprop(self, gaz, mesures):
        """C_V/R du gaz parfait selon CoolProp (hydrogène normal) ; l'écart de H₂ à chaud
        vient de l'étirement de la molécule et de l'anharmonicité, que le modèle ignore."""
        assert GAZ[gaz].capacite(self.T) == pytest.approx(mesures, abs=0.04)

    def test_les_temperatures_caracteristiques(self):
        assert GAZ["H2"].T_rot == pytest.approx(85.35, abs=0.05)
        assert GAZ["H2"].T_vib == pytest.approx(5983, abs=2)

    def test_les_trois_paliers(self):
        assert GAZ["H2"].capacite(20) == pytest.approx(1.5, abs=1e-3)
        assert GAZ["N2"].capacite(100) == pytest.approx(2.5, abs=1e-3)
        assert GAZ["N2"].capacite(3e4) == pytest.approx(3.5, abs=1e-2)


class TestGazDiatomique:
    def test_un_seul_curseur(self):
        assert list(GazDiatomique().run(montrer=False)._slider_de) == ["log_T"]

    def test_les_fleches_palissent_quand_le_mouvement_est_gele(self):
        figure = GazDiatomique("H2").run(montrer=False)
        opacites = {}
        for T in (25, 400):
            figure._slider_de["log_T"].set_val(np.log10(T))
            opacites[T] = [fleches[0].get_alpha() for fleches in figure.fleches]
        assert opacites[25] == pytest.approx([1, 0.08, 0.08], abs=0.01)
        assert opacites[400] == pytest.approx([1, 1, 0.08], abs=0.02)

    def test_le_point_est_sur_la_courbe(self):
        figure = GazDiatomique("CO", temperature=900).run(montrer=False)
        assert figure.point.get_ydata()[0] == pytest.approx(float(GAZ["CO"].capacite(900)[0]))

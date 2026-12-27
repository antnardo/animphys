"""Le puits fini : les états liés et la solution intégrée depuis la gauche, puis la figure."""

import numpy as np
import pytest
from matplotlib.backend_bases import KeyEvent
from scipy.linalg import eigh_tridiagonal

from animphys.calculs.constantes import HBAR, M_E
from animphys.calculs.puits import PuitsFini
from animphys.quantique import PuitsFini as Figure

PUITS = PuitsFini(5.0, 1.0)
CAS = [PUITS, PuitsFini(10.0, 1.0), PuitsFini(0.05, 1.0), PuitsFini(2.0, 2.5)]


class TestPuitsFini:
    @pytest.mark.parametrize("puits", CAS)
    def test_les_niveaux_verifient_les_raccordements(self, puits):
        """k tan(kL/2) = κ pour un état pair, −k / tan(kL/2) = κ pour un état impair."""
        k = np.sqrt(2 * M_E * puits.niveaux) / HBAR
        kappa = np.sqrt(2 * M_E * (puits.profondeur - puits.niveaux)) / HBAR
        tangente = np.tan(k * puits.largeur / 2)
        pair = np.arange(1, puits.nombre + 1) % 2 == 1
        assert np.where(pair, k * tangente, -k / tangente) == pytest.approx(kappa)

    @pytest.mark.parametrize("puits", CAS)
    def test_les_niveaux_sont_ceux_du_hamiltonien_discretise(self, puits):
        x = np.linspace(-8, 8, 8000)
        V = np.where(np.abs(x) < puits.largeur / 2, 0.0, puits.profondeur)
        saut = HBAR**2 / (2 * M_E * (x[1] - x[0]) ** 2)
        reference = eigh_tridiagonal(
            2 * saut + V,
            np.full(x.size - 1, -saut),
            eigvals_only=True,
            select="v",
            select_range=(0, puits.profondeur),
        )
        assert puits.niveaux == pytest.approx(reference, rel=5e-3)

    @pytest.mark.parametrize(("R", "nombre"), [(0.1, 1), (1.5, 1), (1.6, 2), (4.3, 3), (5.7, 4)])
    def test_le_nombre_d_etats_lies(self, R, nombre):
        """R = 4,3 : trois états liés."""
        puits = PuitsFini((2 * R * HBAR) ** 2 / (2 * M_E), 1.0)
        assert pytest.approx(R) == puits.R
        assert puits.nombre == nombre == len(puits.niveaux)

    def test_un_puits_tres_profond_tend_vers_le_puits_infini(self):
        """E_n ≈ n²π²ħ²/2m(L + 2δ)², et toujours sous le niveau du puits infini."""
        puits, n = PuitsFini(1e5, 1.0), np.arange(1, 4)
        delta = HBAR / np.sqrt(2 * M_E * puits.profondeur)
        assert puits.niveau_infini(1) == pytest.approx(0.376, abs=1e-3)
        assert np.all(puits.niveaux[:3] < puits.niveau_infini(n))
        assert puits.niveaux[:3] == pytest.approx(
            puits.niveau_infini(n) / (1 + 2 * delta) ** 2, rel=1e-5
        )

    @pytest.mark.parametrize("E", [0.0, 0.3, 1.0, 3.7, 4.999, 5.0])
    def test_la_solution_verifie_l_equation_de_schrodinger(self, E):
        x = np.linspace(-1.2, 1.2, 24001)
        dx = x[1] - x[0]
        phi = PUITS.solution(x, E)
        V = np.where(np.abs(x) < 0.5, 0.0, 5.0)
        seconde = (phi[2:] - 2 * phi[1:-1] + phi[:-2]) / dx**2
        attendue = 2 * M_E / HBAR**2 * (V - E)[1:-1] * phi[1:-1]
        loin_des_murs = np.abs(np.abs(x[1:-1]) - 0.5) > 2 * dx
        ecart = np.abs(seconde - attendue)[loin_des_murs]
        assert np.max(ecart) < 1e-4 * max(1, np.max(np.abs(attendue)))
        assert np.max(np.abs(np.diff(phi, 2))) < 1e-4 * np.max(np.abs(phi))  # φ' continue

    @pytest.mark.parametrize("n", [1, 2, 3, 4])
    def test_la_divergence_change_de_cote_a_chaque_niveau(self, n):
        En = PUITS.niveaux[n - 1]
        dessous, dessus = PUITS.solution(6.0, En - 1e-3), PUITS.solution(6.0, En + 1e-3)
        assert dessous * dessus < 0
        assert np.sign(dessous) == np.sign(PUITS.ecart(En - 1e-3)) == (-1) ** (n - 1)

    @pytest.mark.parametrize("n", [1, 2, 3, 4])
    def test_un_etat_lie_est_normalise_a_sa_parite_et_ses_noeuds(self, n):
        x = np.linspace(-6, 6, 120001)
        phi = PUITS.etat(x, n)
        assert np.sum(phi**2) * (x[1] - x[0]) == pytest.approx(1)
        assert phi == pytest.approx((-1) ** (n - 1) * phi[::-1], abs=1e-9)
        signes = np.sign(phi[np.abs(phi) > 1e-9])
        assert np.count_nonzero(np.diff(signes)) == n - 1

    def test_l_etat_lie_est_la_solution_a_l_energie_propre(self):
        x = np.linspace(-1, 1, 201)
        phi = PUITS.solution(x, PUITS.niveaux[1])
        assert PUITS.etat(x, 2) / PUITS.etat(-0.5, 2) == pytest.approx(phi, abs=1e-8)


@pytest.fixture
def figure():
    return Figure().run(montrer=False)


def touche(figure, cle):
    toile = figure.fig.canvas
    toile.callbacks.process("key_press_event", KeyEvent("key_press_event", toile, cle))


class TestFigure:
    def test_un_seul_curseur_et_aucun_niveau_au_depart(self, figure):
        assert list(figure._slider_de) == ["E"] and figure.trouves == set()

    def test_les_niveaux_franchis_s_inscrivent(self, figure):
        figure._slider_de["E"].set_val(1.5)
        assert figure.trouves == {1, 2} and figure.n is None
        visibles = [artistes[0].get_visible() for _, artistes in figure.niveaux]
        assert visibles == [True, True, False, False]

    def test_le_verdict_suit_le_cote_de_la_divergence(self, figure):
        for E, signe in ((0.1, "+"), (0.6, "-"), (2.0, "+"), (3.0, "-"), (4.8, "+")):
            figure._slider_de["E"].set_val(E)
            assert rf"\to {signe}\infty" in figure.verdict.get_text()
            assert np.sign(figure.droite.get_ydata()[-1]) == (1 if signe == "+" else -1)

    def test_pres_d_un_niveau_le_curseur_s_accroche(self, figure):
        figure._slider_de["E"].set_val(PUITS.niveaux[1] + 0.01)
        assert figure.n == 2 and "état lié, impair, 1 nœud" in figure.verdict.get_text()
        assert abs(figure.droite.get_ydata()[-1]) < 0.01

    def test_n_parcourt_les_niveaux_puis_revient_au_premier(self, figure):
        suite = []
        for _ in range(5):
            touche(figure, "n")
            suite.append(figure.n)
        assert suite == [1, 2, 3, 4, 1]

    def test_revenir_au_premier_n_inscrit_pas_les_niveaux_sautes(self):
        figure = Figure(energie=4.8).run(montrer=False)
        touche(figure, "n")
        assert figure.trouves == {1}

    def test_d_montre_la_densite_et_r_efface_tout(self, figure):
        touche(figure, "n")
        touche(figure, "d")
        assert np.all(figure.gauche.get_ydata() >= 0)
        touche(figure, "r")
        assert figure.trouves == set() and figure._slider_de["E"].val == figure.E0

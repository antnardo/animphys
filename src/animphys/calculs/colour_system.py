"""Couleur perçue d'un spectre lumineux, rendue en sRGB.

Adapté de C. Hill, « Converting a spectrum to a colour »
(<https://scipython.com/blog/converting-a-spectrum-to-a-colour/>), lui-même tiré
de « specrend » de J. Walker (<https://www.fourmilab.ch/documents/specrend/>).

Chaîne de calcul :

1. spectre S(λ) → XYZ = Σ S(λ)·[x̄, ȳ, z̄](λ)·Δλ, ramené à X + Y + Z = 1 :
   seule la chromaticité compte, la luminosité est fixée plus loin ;
2. adaptation chromatique (Bradford) du blanc de la scène vers le blanc de
   l'écran, comme l'œil s'adapte à l'éclairage ;
3. RGB linéaire par la matrice des primaires ; hors du gamut (une composante
   négative), on écrête les composantes négatives à 0, puis la plus grande est
   ramenée à 1. La désaturation par ajout de blanc de « specrend » (option
   ``desature=True``) garde la longueur d'onde dominante, mais, une fois le
   codage sRGB appliqué, elle tire les rouges spectraux au-delà de 610 nm vers
   le rose : l'écrêtage donne l'arc-en-ciel attendu ;
4. codage sRGB par morceaux (CEI 61966-2-1) : linéaire près du noir, puis
   puissance 1/2,4.

Fonctions colorimétriques : observateur CIE 1931 à 2°, table au pas de 5 nm
entre 380 et 780 nm, interpolée au nanomètre par PCHIP (monotone, sans
dépassement). Les primaires sRGB et le blanc D65 sont définis dans l'espace
CIE 1931.

Blanc : un spectre plat (illuminant E), la « lumière blanche » la plus simple,
n'a pas la chromaticité du blanc D65 de l'écran. Sans adaptation, il sortirait
rosé et les couleurs complémentaires teintées. ``SRGB`` suppose donc une scène
éclairée en lumière d'énergie constante (``scene_white=ILLUMINANT_E``) : un
spectre plat donne exactement #ffffff, tandis que ``xyz_to_rgb`` reste la
conversion sRGB standard (D65 → blanc).
"""

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
from matplotlib.colors import ListedColormap
from scipy.constants import c, h, k
from scipy.interpolate import PchipInterpolator

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

# pyplot (et ses backends) n'est chargé que par les fonctions de tracé : le calcul
# d'une couleur ne doit pas coûter une demi-seconde d'import.

__all__ = [
    "CMF",
    "D_LAMBDA",
    "ILLUMINANT_D65",
    "ILLUMINANT_E",
    "LAMBDAS",
    "SRGB",
    "ColourSystem",
    "empty_spectrum",
    "get_img_rectangle",
    "lambda_to_index",
    "monochromatic_spectrum",
    "planck",
    "plot_degrade",
    "plot_square",
    "plot_wheel",
    "rainbow_to_rgb",
    "xyz_from_xy",
]

_DONNEES = Path(__file__).parent / "data" / "cie1931_2deg_5nm.txt"
_TABLE = np.loadtxt(_DONNEES)

#: Longueurs d'onde (nm) de la grille de calcul : 380 à 780 nm au pas de 1 nm.
LAMBDAS = np.arange(380.0, 781.0, 1.0)
D_LAMBDA = 1.0
#: Fonctions colorimétriques x̄, ȳ, z̄ (CIE 1931, 2°) sur ``LAMBDAS``, forme (N, 3).
CMF = np.clip(PchipInterpolator(_TABLE[:, 0], _TABLE[:, 1:])(LAMBDAS), 0, None)
N = len(LAMBDAS)

# Matrice de Bradford : XYZ → réponses des cônes « aiguisées » pour l'adaptation.
_BRADFORD = np.array(
    [
        [0.8951, 0.2664, -0.1614],
        [-0.7502, 1.7135, 0.0367],
        [0.0389, -0.0685, 1.0296],
    ]
)


def xyz_from_xy(x: float, y: float) -> np.ndarray:
    """Vecteur (x, y, 1 − x − y) d'une chromaticité."""
    return np.array((x, y, 1 - x - y))


ILLUMINANT_D65 = xyz_from_xy(0.3127, 0.3290)  # blanc de l'écran sRGB
# Spectre plat (d'énergie constante), vu par les fonctions colorimétriques de la table :
# (1/3, 1/3) aux arrondis de la table près, si bien qu'un spectre plat donne #ffffff.
ILLUMINANT_E = CMF.sum(axis=0) / CMF.sum()


class ColourSystem:
    """Système de couleurs défini par les chromaticités de ses primaires et de son blanc.

    ``scene_white`` : blanc auquel l'observateur de la scène est adapté, utilisé par
    ``spec_to_rgb`` ; par défaut celui de l'écran (pas d'adaptation).
    """

    def __init__(
        self,
        red: np.ndarray,
        green: np.ndarray,
        blue: np.ndarray,
        white: np.ndarray,
        scene_white: np.ndarray | None = None,
    ) -> None:
        self.red, self.green, self.blue = red, green, blue
        self.white = white
        self.scene_white = white if scene_white is None else scene_white
        # Matrice de chromaticité (rgb → xyz), puis mise à l'échelle pour que
        # rgb = (1, 1, 1) corresponde au blanc : T convertit xyz → rgb linéaire.
        M = np.vstack((red, green, blue)).T
        MI = np.linalg.inv(M)
        wscale = MI @ white
        self.T = MI / wscale[:, np.newaxis]
        self.adaptation = self._bradford(self.scene_white, self.white)

    @staticmethod
    def _bradford(source: np.ndarray, destination: np.ndarray) -> np.ndarray:
        """Matrice d'adaptation chromatique de Bradford, d'un blanc à l'autre."""
        cones_source = _BRADFORD @ (source / source[1])
        cones_destination = _BRADFORD @ (destination / destination[1])
        gains = np.diag(cones_destination / cones_source)
        return np.linalg.inv(_BRADFORD) @ gains @ _BRADFORD

    @property
    def lambdas(self) -> np.ndarray:
        """Longueurs d'onde (nm) sur lesquelles les spectres sont attendus."""
        return LAMBDAS.copy()

    @property
    def delta_lambda(self) -> float:
        return D_LAMBDA

    @staticmethod
    def encode(rgb: npt.ArrayLike) -> np.ndarray:
        """Codage sRGB (« gamma ») d'un rgb linéaire entre 0 et 1."""
        lineaire = np.clip(np.asarray(rgb, float), 0, 1)
        return np.where(
            lineaire <= 0.0031308,
            12.92 * lineaire,
            1.055 * lineaire ** (1 / 2.4) - 0.055,
        )

    @staticmethod
    def decode(rgb: npt.ArrayLike) -> np.ndarray:
        """Décodage sRGB : rgb codé entre 0 et 1 → rgb linéaire (inverse de ``encode``)."""
        code = np.clip(np.asarray(rgb, float), 0, 1)
        return np.where(code <= 0.04045, code / 12.92, ((code + 0.055) / 1.055) ** 2.4)

    def xyz_to_rgb(
        self,
        xyz: npt.ArrayLike,
        out_fmt: str | None = None,
        encode: bool = True,
        desature: bool = False,
    ) -> Any:
        """xyz → rgb, plus grande composante ramenée à 1.

        Hors du gamut, les composantes négatives sont mises à 0, ou, avec
        ``desature=True``, la couleur est désaturée (ajout de blanc) jusqu'à y entrer.
        ``out_fmt`` : None (composantes entre 0 et 1), ``"html"`` (« #rrggbb ») ou
        ``"int8"`` (entiers 0-255). ``encode=False`` rend le rgb linéaire.
        """
        rgb = self.T @ np.asarray(xyz, float)
        if np.any(rgb < 0):
            rgb = rgb - np.min(rgb) if desature else np.clip(rgb, 0, None)
        if np.any(rgb != 0):
            rgb = rgb / np.max(rgb)
        if encode:
            rgb = self.encode(rgb)
        if out_fmt == "html":
            return self.rgb_to_hex(rgb)
        if out_fmt == "int8":
            return self.rgb_to_int8(rgb)
        if out_fmt is not None:
            raise ValueError(f"out_fmt inconnu : {out_fmt!r} (None, 'html' ou 'int8').")
        return rgb

    def rgb_to_xyz(self, rgb: npt.ArrayLike, encode: bool = True) -> np.ndarray:
        """rgb (codé sRGB, ou linéaire avec ``encode=False``) → chromaticité xyz,
        x + y + z = 1 : inverse de ``xyz_to_rgb`` à la luminosité près."""
        lineaire = self.decode(rgb) if encode else np.asarray(rgb, float)
        XYZ = np.linalg.solve(self.T, lineaire)
        total = np.sum(XYZ)
        return XYZ if total == 0 else XYZ / total

    def spec_to_xyz(self, spec: npt.ArrayLike, lambdas: npt.ArrayLike | None = None) -> np.ndarray:
        """Chromaticité xyz (x + y + z = 1) d'un spectre.

        Le spectre est donné sur ``LAMBDAS`` (380-780 nm, pas de 1 nm), ou sur la grille
        ``lambdas`` (nm), auquel cas il est interpolé linéairement (nul au-delà).
        """
        spectre = np.asarray(spec, float)
        if lambdas is not None:
            spectre = np.interp(LAMBDAS, np.asarray(lambdas, float), spectre, left=0, right=0)
        if spectre.shape != LAMBDAS.shape:
            raise ValueError(
                f"Le spectre doit avoir {N} valeurs, sur LAMBDAS (reçu {spectre.shape})."
            )
        XYZ = spectre @ CMF * D_LAMBDA
        total = np.sum(XYZ)
        return XYZ if total == 0 else XYZ / total

    def spec_to_rgb(
        self,
        spec: npt.ArrayLike,
        out_fmt: str | None = None,
        encode: bool = True,
        desature: bool = False,
        lambdas: npt.ArrayLike | None = None,
    ) -> Any:
        """Couleur d'un spectre, adaptée du blanc de la scène à celui de l'écran.

        Voir ``spec_to_xyz`` pour ``lambdas`` et ``xyz_to_rgb`` pour les autres options.
        """
        xyz = self.adaptation @ self.spec_to_xyz(spec, lambdas)
        return self.xyz_to_rgb(xyz, out_fmt=out_fmt, encode=encode, desature=desature)

    @staticmethod
    def rgb_to_int8(rgb: npt.ArrayLike) -> np.ndarray:
        """rgb entre 0 et 1 → entiers de 0 à 255 (arrondis)."""
        return np.round(255 * np.asarray(rgb, float)).astype(int)

    @staticmethod
    def int8_to_rgb(rgb: npt.ArrayLike) -> np.ndarray:
        """Entiers de 0 à 255 → rgb entre 0 et 1 (inverse de ``rgb_to_int8``)."""
        return np.asarray(rgb, float) / 255

    @staticmethod
    def rgb_to_hex(rgb: npt.ArrayLike) -> str:
        """rgb entre 0 et 1 → chaîne HTML « #rrggbb »."""
        r, g, b = ColourSystem.rgb_to_int8(rgb)
        return f"#{r:02x}{g:02x}{b:02x}"

    @staticmethod
    def hex_to_rgb(html: str) -> np.ndarray:
        """Chaîne HTML « #rrggbb » → rgb entre 0 et 1 (inverse de ``rgb_to_hex``)."""
        texte = html.lstrip("#")
        if len(texte) != 6:
            raise ValueError(f"Couleur HTML attendue sous la forme #rrggbb (reçu {html!r}).")
        return ColourSystem.int8_to_rgb([int(texte[i : i + 2], 16) for i in (0, 2, 4)])

    @staticmethod
    def rgb_to_cmap(couleurs: npt.ArrayLike) -> ListedColormap:
        """Liste de couleurs rgb (entre 0 et 1) → carte de couleurs matplotlib."""
        return ListedColormap(np.asarray(couleurs, float))


SRGB = ColourSystem(
    red=xyz_from_xy(0.64, 0.33),
    green=xyz_from_xy(0.30, 0.60),
    blue=xyz_from_xy(0.15, 0.06),
    white=ILLUMINANT_D65,
    scene_white=ILLUMINANT_E,
)


def lambda_to_index(lam: float) -> int:
    """Indice de ``LAMBDAS`` le plus proche de ``lam`` (nm), borné à la grille."""
    return int(np.clip(round((lam - LAMBDAS[0]) / D_LAMBDA), 0, N - 1))


def empty_spectrum() -> np.ndarray:
    """Spectre nul sur ``LAMBDAS``."""
    return np.zeros_like(LAMBDAS, dtype=float)


def monochromatic_spectrum(lam: float) -> np.ndarray:
    """Raie unique à la longueur d'onde de ``LAMBDAS`` la plus proche de ``lam`` (nm)."""
    spectre = empty_spectrum()
    spectre[lambda_to_index(lam)] = 1
    return spectre


def planck(lam: npt.ArrayLike, T: npt.ArrayLike) -> Any:
    """Luminance spectrale B_λ(λ, T) d'un corps noir, en W·sr⁻¹·m⁻³ (W·sr⁻¹·m⁻² par m).

    ``lam`` en nm, ``T`` en K.
    """
    lam_m = np.asarray(lam, float) * 1e-9
    with np.errstate(over="ignore"):
        return 2 * h * c**2 / lam_m**5 / np.expm1(h * c / (lam_m * k * np.asarray(T, float)))


def rainbow_to_rgb(colour_system: ColourSystem = SRGB, **kwargs: Any) -> list[Any]:
    """Couleur de chaque raie monochromatique de ``LAMBDAS``."""
    return [colour_system.spec_to_rgb(monochromatic_spectrum(lam), **kwargs) for lam in LAMBDAS]


# --- tracés --------------------------------------------------------------------------------


def _image_rgb(couleurs: npt.ArrayLike) -> np.ndarray:
    """Couleurs rgb entre 0 et 1 (flottants) ou entre 0 et 255 (entiers) → flottants 0-1."""
    tableau = np.asarray(couleurs)
    if np.issubdtype(tableau.dtype, np.integer):
        return tableau / 255
    return tableau.astype(float)


def plot_square(r: float, g: float, b: float, size: int = 32) -> tuple["Figure", "Axes"]:
    """Carré uni de couleur (r, g, b), composantes entre 0 et 255."""
    import matplotlib.pyplot as plt

    carre = np.empty((size, size, 3))
    carre[...] = _image_rgb(np.array([r, g, b], dtype=int))
    fig, ax = plt.subplots()
    ax.imshow(carre, interpolation="nearest")
    ax.set_axis_off()
    return fig, ax


def get_img_rectangle(array: npt.ArrayLike, height: int | None = None) -> np.ndarray:
    """Image (hauteur, N, 3) d'un dégradé de N couleurs, pour ``imshow``.

    Couleurs entre 0 et 1 (flottants) ou entre 0 et 255 (entiers).
    """
    couleurs = _image_rgb(array)
    hauteur = max(1, len(couleurs) // 10) if height is None else height
    return np.broadcast_to(couleurs, (hauteur, *couleurs.shape)).copy()


def plot_degrade(
    array: npt.ArrayLike,
    x: npt.ArrayLike | None = None,
    xlabel: str = "",
    height: int | None = None,
    figsize: tuple[float, float] | None = None,
    ax: "Axes | None" = None,
) -> tuple["Figure", "Axes"]:
    """Bande de couleurs ; avec ``x`` (même longueur), l'axe horizontal est gradué en x."""
    import matplotlib.pyplot as plt

    image = get_img_rectangle(array, height)
    hauteur, largeur, _ = image.shape
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()  # type: ignore[assignment]
    if x is None:
        ax.imshow(image, interpolation="nearest")
        ax.get_xaxis().set_visible(False)
    else:
        abscisses = np.asarray(x, float)
        m, M = float(abscisses.min()), float(abscisses.max())
        ax.imshow(image, interpolation="nearest", extent=(m, M, 0, (M - m) * hauteur / largeur))
        ax.set_xlabel(xlabel)
    ax.get_yaxis().set_visible(False)
    return fig, ax


def plot_wheel(
    array: npt.ArrayLike,
    r_int: float = 0.0,
    r_ext: float = 1.0,
    figsize: tuple[float, float] | None = None,
    ax: "Axes | None" = None,
) -> tuple["Figure", "Axes"]:
    """Anneau de couleurs entre les rayons ``r_int`` et ``r_ext`` (axes polaires, rayon
    maximal 1), la première couleur à l'angle 0, dans le sens trigonométrique.
    """
    import matplotlib.pyplot as plt

    couleurs = _image_rgb(array)
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize, subplot_kw={"projection": "polar"})
    else:
        fig = ax.get_figure()  # type: ignore[assignment]
    angles = np.linspace(0, 2 * np.pi, len(couleurs) + 1)
    rayons = np.array([r_int, r_ext])
    indices = np.arange(len(couleurs))[np.newaxis, :]
    carte = ListedColormap(couleurs)
    ax.pcolormesh(
        angles, rayons, indices, cmap=carte, vmin=-0.5, vmax=len(couleurs) - 0.5, shading="flat"
    )
    ax.set_ylim(0, 1)
    ax.grid(False)
    ax.set_yticks([])
    return fig, ax

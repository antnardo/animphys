# animphys

Vingt-neuf animations de physique à projeter en cours, du niveau de la licence et des
classes préparatoires : ondes, optique, mécanique quantique, physique statistique,
thermique, électrochimie. Chacune s'ouvre dans une fenêtre où l'on règle un paramètre,
et que l'on met en pause pour commenter.

## Installation

Python 3.11 ou plus ; numpy, scipy et matplotlib s'installent avec le paquet.

```bash
git clone https://github.com/antnardo/animphys
cd animphys
pip install .
```

Une animation se lance par son script :

```bash
python scripts/MQ/PuitsFini.py
```

Les paramètres sont en tête du script, avec leur unité.

## Commandes

| Commande | Effet |
| --- | --- |
| clic ou espace | pause, reprise |
| `+` et `-` | deux fois plus vite, deux fois moins vite |
| `r` | recommencer |

Les figures sans déroulement dans le temps, comme le puits fini, n'ont ni pause ni vitesse.
Les autres touches sont données avec chaque animation.

## Les animations

- Mécanique : [Anneau sur une tige en rotation](#anneau-sur-une-tige-en-rotation)
- Mécanique quantique : [Effet tunnel](#effet-tunnel), [Paquet d'ondes libre et inégalité de Heisenberg](#paquet-dondes-libre-et-inégalité-de-heisenberg), [Quantification par le puits fini](#quantification-par-le-puits-fini), [Superposition d'états dans le puits infini](#superposition-détats-dans-le-puits-infini)
- Ondes : [Onde progressive](#onde-progressive), [Onde stationnaire](#onde-stationnaire), [Vitesse de phase et vitesse de groupe](#vitesse-de-phase-et-vitesse-de-groupe), [Paquet d'ondes par superposition](#paquet-dondes-par-superposition), [Polarisation d'une onde plane](#polarisation-dune-onde-plane), [Réflexion sur un conducteur parfait](#réflexion-sur-un-conducteur-parfait), [Effet de peau](#effet-de-peau), [Guide d'ondes](#guide-dondes), [Lignes de champ d'un dipôle oscillant](#lignes-de-champ-dun-dipôle-oscillant), [Rayonnement d'une charge accélérée](#rayonnement-dune-charge-accélérée)
- Optique : [Michelson en lame d'air](#michelson-en-lame-dair), [Michelson en coin d'air](#michelson-en-coin-dair), [Localisation des franges du coin d'air](#localisation-des-franges-du-coin-dair), [Trous d'Young en lumière blanche](#trous-dyoung-en-lumière-blanche)
- Physique statistique : [Atmosphère isotherme et expérience de Perrin](#atmosphère-isotherme-et-expérience-de-perrin), [Loi de Boltzmann](#loi-de-boltzmann), [Marche aléatoire](#marche-aléatoire), [Système à deux niveaux](#système-à-deux-niveaux), [Fluctuations de l'énergie](#fluctuations-de-lénergie), [Capacité thermique d'un gaz diatomique](#capacité-thermique-dun-gaz-diatomique)
- Thermique : [Diffusion thermique dans une barre](#diffusion-thermique-dans-une-barre), [Température de contact](#température-de-contact)
- Signal : [Fenêtrage et fuite spectrale](#fenêtrage-et-fuite-spectrale)
- Électrochimie : [Montage à trois électrodes](#montage-à-trois-électrodes)

### Mécanique

#### Anneau sur une tige en rotation

![Anneau sur une tige en rotation : les trajectoires en spirale, sans et avec frottement](captures/AnneauTigeTournante.png)

Un anneau glisse sur une tige horizontale qui tourne à vitesse constante. On trace sa trajectoire vue du sol, avec et sans frottement, jusqu'à la butée au bout de la tige. Une seconde figure compare r(t) à la solution exacte sans frottement, r₀ ch(ωt).

On règle dans le script la vitesse de rotation, la position de lâcher et le coefficient de frottement.

```bash
python scripts/Meca/AnneauTigeTournante.py
```

### Mécanique quantique

#### Effet tunnel

![Effet tunnel : le paquet d'ondes en partie réfléchi, en partie transmis par la barrière](captures/EffetTunnel.png)

Un paquet d'ondes gaussien arrive sur une barrière plus haute que son énergie : une partie est réfléchie, l'autre traverse, et la probabilité de transmission s'affiche. La figure montre |ψ|, où la partie transmise se voit mieux que sur |ψ|².

On règle la largeur de la barrière au curseur ; sa hauteur, la masse et l'énergie du paquet, dans le script.

```bash
python scripts/MQ/EffetTunnel.py
```

#### Paquet d'ondes libre et inégalité de Heisenberg

![Paquet d'ondes libre et inégalité de Heisenberg : le paquet étalé, sa distribution d'impulsion et le plan (Δx, Δp)](captures/PaquetLibre.png)

Un électron libre, décrit par un paquet gaussien. À t = 0, réduire Δx augmente Δp : le point reste sur l'hyperbole Δx·Δp = ħ/2. Puis le paquet s'étale, d'autant plus vite qu'il était étroit, alors que la distribution d'impulsion ne change pas.

On règle Δx à t = 0 au curseur ; l'impulsion moyenne et la durée, dans le script. L'animation s'ouvre en pause.

```bash
python scripts/MQ/PaquetLibre.py
```

#### Quantification par le puits fini

![Quantification par le puits fini : entre deux niveaux, la solution diverge à droite du puits](captures/PuitsFini.png)

La solution de l'équation de Schrödinger stationnaire pour un électron dans un puits, à l'énergie choisie. Évanescente à gauche du puits, elle diverge à droite, sauf aux énergies propres : les niveaux franchis s'inscrivent avec leur fonction d'onde, à côté de ceux du puits infini.

On règle l'énergie au curseur ; la profondeur et la largeur du puits, dans le script. Touches : `n`, niveau suivant ; `d`, φ ou |φ|² ; `r`, effacer les niveaux.

```bash
python scripts/MQ/PuitsFini.py
```

#### Superposition d'états dans le puits infini

![Superposition d'états dans le puits infini : les niveaux et leurs probabilités, Ψ et la densité de probabilité](captures/PuitsInfini.png)

Chaque état stationnaire tourne dans le plan complexe à sa propre pulsation, proportionnelle à n². La densité de probabilité d'une superposition évolue donc au cours du temps, alors que celle d'un état stationnaire seul est immobile.

On règle dans le script les poids et les phases des états.

```bash
python scripts/MQ/PuitsInfini.py
```

### Ondes

#### Onde progressive

![Onde progressive : une impulsion et les points fixes qu'elle soulève à son passage](captures/OndeProgressive.png)

Une onde f(x − ct) se propage sans se déformer. Les points verts et orange, d'abscisse fixe, ne font que monter et descendre ; le point noir suit l'onde à la vitesse c.

On règle dans le script la forme de l'onde (gaussienne, sinus ou amortie), sa longueur d'onde et sa fréquence.

```bash
python scripts/Ondes/OndeProgressive.py
```

#### Onde stationnaire

![Onde stationnaire : l'incidente, la réfléchie et leur somme, avec ses nœuds et ses ventres](captures/OndeStationnaire.png)

Une onde sinusoïdale se réfléchit en x = 0. Sa somme avec la réfléchie vibre sur place : nœuds immobiles tous les λ/2, ventres d'amplitude double. Si la réflexion est partielle, l'onde n'est plus que partiellement stationnaire.

On règle au curseur le rapport r des amplitudes réfléchie et incidente ; les boutons montrent ou cachent chaque onde. Touche : `c`, cacher l'incidente et la réfléchie.

```bash
python scripts/Ondes/OndeStationnaire.py
```

#### Vitesse de phase et vitesse de groupe

![Vitesse de phase et vitesse de groupe : la relation de dispersion et le paquet, dont une crête et l'enveloppe sont suivies](captures/PaquetDispersif.png)

Un paquet d'ondes dans un milieu dispersif : les crêtes avancent à la vitesse de phase, l'enveloppe à la vitesse de groupe. Sur la relation de dispersion, la première est la pente de la corde, la seconde celle de la tangente.

On règle la largeur du spectre au curseur ; la relation de dispersion (plasma, houle, capillarité, Klein-Gordon, Schrödinger ou milieu non dispersif), dans le script.

```bash
python scripts/Ondes/PaquetDispersif.py
```

#### Paquet d'ondes par superposition

![Paquet d'ondes par superposition : un paquet de houle, somme de cent une ondes planes](captures/PaquetSuperposition.png)

Le calcul, écrit dans le script, somme des ondes planes de vecteurs d'onde voisins pour former un paquet de houle en eau profonde. Un diagramme espace-temps s'ouvre avec l'animation : les crêtes y avancent deux fois plus vite que l'enveloppe.

On règle dans le script la relation de dispersion, la longueur d'onde, la largeur du spectre et le nombre d'ondes.

```bash
python scripts/Ondes/PaquetSuperposition.py
```

#### Polarisation d'une onde plane

![Polarisation d'une onde plane : les champs E et B d'une onde polarisée circulairement](captures/Polarisation3D.png)

Les champs E et B d'une onde plane progressive harmonique dans le vide, en trois dimensions. La polarisation est rectiligne, circulaire ou elliptique selon le déphasage et les amplitudes des composantes de E.

On règle aux curseurs le déphasage de E_z par rapport à E_y et l'amplitude de E_z. La vue tourne à la souris.

```bash
python scripts/Ondes/Polarisation3D.py
```

#### Réflexion sur un conducteur parfait

![Réflexion sur un conducteur parfait : les ondes stationnaires de E et de B devant le conducteur](captures/ReflexionConducteur.png)

Une onde plane arrive sous incidence normale sur un conducteur parfait. Les nœuds de E et de B sont décalés de λ/4 : E est nul sur la paroi, B y a un ventre, et le courant surfacique y oscille en phase avec lui.

Les boutons montrent ou cachent l'incidente, la réfléchie et leur somme. Touche : `c`, cacher l'incidente et la réfléchie.

```bash
python scripts/Ondes/ReflexionConducteur.py
```

#### Effet de peau

![Effet de peau : les champs E et B atténués dans l'épaisseur du cuivre](captures/EffetPeau.png)

Une onde pénètre dans un conducteur ohmique : le champ et la densité de courant oscillent en s'atténuant sur l'épaisseur de peau δ, qui diminue comme l'inverse de la racine de la fréquence.

On règle la fréquence au curseur, de 100 kHz à 10 GHz ; la conductivité et la profondeur représentée, dans le script. Les boutons montrent ou cachent E, B et l'enveloppe.

```bash
python scripts/Ondes/EffetPeau.py
```

#### Guide d'ondes

![Guide d'ondes : les lignes de B du mode TE₁ et la relation de dispersion](captures/GuideOndes.png)

Un mode TE_n entre deux plans conducteurs : les lignes de B, ou le champ E perpendiculaire à la figure, et le point de fonctionnement sur la relation de dispersion. Sous sa fréquence de coupure, le mode est évanescent.

On règle la pulsation au curseur. Boutons ou touches : `1`, `2`, `3`, le mode ; `b`, le champ B ou E.

```bash
python scripts/Ondes/GuideOndes.py
```

#### Lignes de champ d'un dipôle oscillant

![Lignes de champ d'un dipôle oscillant : les boucles de champ détachées s'éloignent du dipôle](captures/DipoleOscillant.png)

Le champ électrique exact d'un dipôle, dans un plan contenant son axe. Près de lui, les lignes sont celles du dipôle statique ; au-delà de r ≈ λ/2π, elles se referment, se détachent et partent à la célérité c. Rien n'est rayonné dans l'axe.

On règle dans le script la taille de la figure, en longueurs d'onde, et le nombre de lignes.

```bash
python scripts/Ondes/DipoleOscillant.py
```

#### Rayonnement d'une charge accélérée

![Rayonnement d'une charge accélérée : le champ rayonné par une charge qui oscille sur une droite](captures/RayonnementCharge.png)

Le champ rayonné reproduit l'accélération qu'avait la charge à l'instant retardé t − r/c. Une charge qui oscille sur une droite ne rayonne pas dans l'axe de son mouvement ; en mouvement circulaire, elle rayonne dans toutes les directions du plan. Le noir des flèches donne la norme du champ.

Touches : `1`, mouvement linéaire ; `2`, circulaire ; `3`, la charge suit la souris, et un geste brusque émet une impulsion.

```bash
python scripts/Ondes/RayonnementCharge.py
```

### Optique

#### Michelson en lame d'air

![Michelson en lame d'air : les anneaux du doublet du sodium et l'éclairement sur un diamètre](captures/MichelsonLameAir.png)

Les anneaux d'égale inclinaison d'un Michelson éclairé par une source étendue. Quand l'épaisseur diminue, ils rentrent au centre et s'élargissent. Avec le doublet du sodium, le contraste s'annule périodiquement.

On règle aux curseurs l'épaisseur, la longueur d'onde et l'écart du doublet ; la source (raie, doublet ou spectre plat), dans le script.

```bash
python scripts/Optique/MichelsonLameAir.py
```

#### Michelson en coin d'air

![Michelson en coin d'air : les franges en lumière blanche autour de la frange centrale](captures/MichelsonCoinAir.png)

Les franges d'égale épaisseur, parallèles à l'arête du coin. En lumière blanche, quelques franges irisées entourent la frange centrale, puis vient le blanc d'ordre supérieur.

On règle aux curseurs l'angle, l'épaisseur au centre, la longueur d'onde et la largeur du spectre ; la source, dans le script.

```bash
python scripts/Optique/MichelsonCoinAir.py
```

#### Localisation des franges du coin d'air

![Localisation des franges du coin d'air : en superposant les incidences, les franges ne restent nettes que près des miroirs](captures/LocalisationCoinAir.png)

Une onde plane réfléchie par les deux miroirs donne des franges dans tout l'espace. Superposer des incidences différentes, comme le fait une source étendue, les brouille partout sauf au voisinage des miroirs. L'angle du coin est très exagéré.

On règle aux curseurs l'angle, la longueur d'onde, l'incidence et la position de l'écran. Touches : `s`, superposer les incidences ; `r`, recommencer ; flèches haut et bas, déplacer l'écran.

```bash
python scripts/Optique/LocalisationCoinAir.py
```

#### Trous d'Young en lumière blanche

![Trous d'Young en lumière blanche : les franges irisées et le spectre cannelé au point visé](captures/YoungLumiereBlanche.png)

Une frange centrale blanche, bordée de franges irisées, puis le blanc d'ordre supérieur. En chaque point, le spectre est cannelé : les longueurs d'onde en interférence destructive y manquent.

On choisit le point en cliquant sur les franges, ou par les flèches gauche et droite. Les curseurs règlent le spectre de la source et la largeur du champ.

```bash
python scripts/Optique/YoungLumiereBlanche.py
```

### Physique statistique

#### Atmosphère isotherme et expérience de Perrin

![Atmosphère isotherme et expérience de Perrin : les molécules et leur densité, proche de la loi exponentielle](captures/AtmosphereIsotherme.png)

Des particules soumises à la pesanteur et à l'agitation thermique : parties d'une répartition uniforme, elles rejoignent le facteur de Boltzmann. La même loi vaut pour l'air, sur 10 km, et pour les grains de l'émulsion de Perrin, sur 100 µm, avec ses comptages.

On règle au curseur la température de l'air ou le rayon des grains ; le bouton passe de l'un à l'autre.

```bash
python scripts/PhyStat/AtmosphereIsotherme.py
```

#### Loi de Boltzmann

![Loi de Boltzmann : les populations moyennes rejoignent la loi exacte](captures/Boltzmann.png)

Dix-huit oscillateurs isolés s'échangent des quanta au hasard. Leurs populations fluctuent beaucoup (barres), mais leur moyenne dans le temps (points) rejoint la loi exacte pour 18 oscillateurs, proche de la loi de Boltzmann.

On règle dans le script le nombre d'oscillateurs et leur énergie initiale. Touches : flèches haut et bas, chauffer et refroidir ; `a`, accélérer ou ralentir.

```bash
python scripts/PhyStat/Boltzmann.py
```

#### Marche aléatoire

![Marche aléatoire : quatre marches et la moyenne de r² sur mille marches](captures/Brownien.png)

Des marches au hasard, tracées l'une après l'autre. Le carré de la distance à l'origine est imprévisible pour chacune, mais sa moyenne sur mille marches est proportionnelle au nombre de pas.

On règle dans le script la longueur, le nombre de pas et le nombre de marches.

```bash
python scripts/PhyStat/Brownien.py
```

#### Système à deux niveaux

![Système à deux niveaux : les populations, l'énergie et la capacité thermique à son maximum](captures/DeuxNiveaux.png)

Des particules indépendantes réparties sur deux niveaux ±ε, au contact d'un thermostat. La capacité thermique s'annule à basse et à haute température, avec un maximum entre les deux : l'anomalie de Schottky.

On règle la température au curseur.

```bash
python scripts/PhyStat/DeuxNiveaux.py
```

#### Fluctuations de l'énergie

![Fluctuations de l'énergie : l'écart type relatif mesuré suit 1/√N](captures/Fluctuations.png)

L'énergie de N particules au contact d'un thermostat, tirée au hasard à chaque image. Son écart type relatif décroît comme 1/√N : pour un système macroscopique, l'énergie se confond avec sa moyenne.

On règle N au curseur, de 1 à 100 000 ; laisser quelques secondes à chaque valeur, dont le point reste affiché.

```bash
python scripts/PhyStat/Fluctuations.py
```

#### Capacité thermique d'un gaz diatomique

![Capacité thermique d'un gaz diatomique : les paliers 3/2, 5/2 et 7/2 du dihydrogène](captures/GazDiatomique.png)

La capacité thermique du dihydrogène, calculée sur ses niveaux de rotation et de vibration. La rotation puis la vibration se dégèlent quand la température augmente ; la contribution de chaque mouvement s'affiche.

On règle la température au curseur ; le gaz (H₂, N₂ ou CO), dans le script.

```bash
python scripts/PhyStat/GazDiatomique.py
```

### Thermique

#### Diffusion thermique dans une barre

![Diffusion thermique dans une barre : le profil gaussien de température qui s'étale](captures/DiffusionBoite.png)

La température d'une barre isolée à ses deux bouts, à partir d'un profil gaussien. L'équation de la diffusion est résolue dans le script, par différences finies explicites.

On règle dans le script le profil initial, le coefficient de diffusion et le pas de temps.

```bash
python scripts/Thermo/DiffusionBoite.py
```

#### Température de contact

![Température de contact : la peau et le bois, et la température constante de l'interface](captures/TemperatureContact.png)

La main touche un objet à température ambiante. L'interface prend aussitôt une température fixée par les effusivités des deux matériaux : proche de celle de la peau sur du bois, proche de celle de la pièce sur de l'acier.

On règle dans le script les deux matériaux, parmi huit, et leurs températures initiales.

```bash
python scripts/Thermo/TemperatureContact.py
```

### Signal

#### Fenêtrage et fuite spectrale

![Fenêtrage et fuite spectrale : un nombre non entier de périodes étale la raie](captures/Fenetrage.png)

Le spectre d'un cosinus échantillonné pendant une durée finie. Si elle contient un nombre entier de périodes, la transformée de Fourier discrète ne montre qu'une raie ; sinon, celle-ci fuit sur les fréquences voisines.

On règle aux curseurs la fréquence et la durée ; la fréquence d'échantillonnage, dans le script : sous 2 f₀, le repliement apparaît. Le bouton revient à un nombre entier de périodes.

```bash
python scripts/Signal/Fenetrage.py
```

### Électrochimie

#### Montage à trois électrodes

![Montage à trois électrodes : le montage et le point de fonctionnement sur les courbes courant-potentiel](captures/TroisElectrodes.png)

Le générateur impose la tension entre l'électrode de travail et la contre-électrode ; on mesure le courant, et le potentiel par rapport à la référence. Le point de fonctionnement se déplace sur les courbes courant-potentiel des deux électrodes, du palier de diffusion au mur du solvant.

On règle la tension au curseur ; les surfaces des électrodes et la résistance de la solution, dans le script.

```bash
python scripts/Chimie/TroisElectrodes.py
```

## Écrire une animation

Une animation est une classe qui donne son état, son pas et son dessin ; `Animation`
apporte la fenêtre, la pause, la vitesse et les curseurs. Pour un calcul déjà fait, `Film`
fait défiler des profils et `Trace` parcourt des trajectoires :

```python
import numpy as np

from animphys import Film

x = np.linspace(0, 1, 200)
t = np.linspace(0, 2, 100)
Film(x, [np.sin(2 * np.pi * (x - ti)) for ti in t], t, ylim=(-1.1, 1.1)).run()
```

## Développement

```bash
uv run pytest
uv run ruff check src tests scripts captures
python captures/captures.py              # refait toutes les captures
python captures/captures.py PuitsFini    # ou une seule
```

## Crédits

- Henri Gonnord a écrit les premières versions de cinq animations : l'onde progressive, le
  paquet d'ondes dispersif, le Michelson en lame d'air et en coin d'air, et les trous
  d'Young en lumière blanche.
- La résolution de l'équation de Schrödinger est adaptée de
  [pySchrodinger](https://github.com/jakevdp/pySchrodinger), de Jake VanderPlas (licence BSD).
- Le calcul des couleurs est adapté d'un
  [article de Christian Hill](https://scipython.com/blog/converting-a-spectrum-to-a-colour/),
  lui-même tiré de [specrend](https://www.fourmilab.ch/documents/specrend/), de John Walker.

## Licence

Code sous licence [MIT](LICENSE), © Antonin Marchand.

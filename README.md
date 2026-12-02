# Prévision des ventes en magasin : modèles classiques contre modèle de fondation

Un banc d'essai pour prévoir les ventes quotidiennes d'une chaîne de magasins de sport, 28 jours à l'avance. On compare des méthodes simples, une méthode statistique, un modèle d'apprentissage automatique et **Chronos-Bolt**, un modèle de fondation pour séries temporelles (Amazon), utilisé sans entraînement sur nos données.

La question : **un modèle de fondation fait-il mieux que des méthodes classiques bien réglées, et à quel coût ?**

## Données

`data/generer_series.py` génère 48 séries (8 magasins × 6 rayons), jour par jour, du 01/01/2025 au 31/12/2026. Elles sont fictives mais construites comme de vraies ventes :
- saisonnalité annuelle propre à chaque rayon (le ski en hiver, la natation l'été) ;
- effet du jour de la semaine (le samedi est presque deux fois plus fort qu'un lundi) ;
- légère tendance, différente pour chaque série ;
- magasins fermés les jours fériés ;
- bruit aléatoire de Poisson, comme pour des comptages d'articles.

Graine fixe : les données sont reproductibles.

Comme les données sont générées, on connaît **la vraie moyenne** qui a servi à tirer chaque vente. Aucune méthode n'y a accès. Mais elle donne une référence rare : **l'erreur minimale possible** (« oracle »), due au seul hasard des ventes.

## Méthodes (`src/methodes.py`)

| méthode | principe |
|---|---|
| naïve | demain = aujourd'hui |
| naïve saisonnière | lundi prochain = lundi dernier |
| moyenne saisonnière | lundi prochain = moyenne des 4 derniers lundis |
| Holt-Winters | lissage exponentiel, tendance amortie, saisonnalité hebdomadaire (statsmodels), un modèle par série |
| gradient boosting | un seul modèle pour les 48 séries (scikit-learn), variables de calendrier et retards d'au moins 28 jours : prévision directe, sans fuite du futur |
| Chronos-Bolt small | modèle de fondation pré-entraîné (Hugging Face), zéro-shot : on lui donne l'historique, il renvoie des quantiles ; on garde la médiane |

## Protocole (`src/benchmark.py`)

- **Horizon 28 jours**, utile pour préparer les plannings d'un magasin.
- **4 origines glissantes** : on prévoit les 4 dernières périodes de 28 jours, de septembre à décembre 2026. À chaque fois, une méthode ne voit que le passé.
- **Métriques** :
  - **MAE** : erreur absolue moyenne, en articles par jour ;
  - **MASE** : MAE divisée par celle de la naïve saisonnière sur l'historique. Elle permet de comparer des séries de tailles différentes. Sous 1, on bat « lundi prochain = lundi dernier » ;
  - **biais** : erreur moyenne signée (positif = on prévoit trop).
- **Coût** : temps de calcul et énergie estimée (CodeCarbon).

## Utilisation

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
make donnees          # crée data/ventes_quotidiennes.csv
make benchmark        # toutes les méthodes, y compris Chronos (télécharge le modèle la première fois)
make sans-chronos     # sans le modèle de fondation
```

Sorties : `results/benchmark.csv` (détail par série et par origine), `results/synthese.csv`, `results/exemples.png`.

## Résultats

Mac Apple Silicon, VM Ubuntu 24.04 ARM, 4 cœurs, CPU seul. 48 séries × 4 origines, horizon 28 jours.

| méthode | MAE (articles/jour) | MASE | biais | temps | énergie |
|---|---|---|---|---|---|
| naïve | 4,52 | 1,32 | −0,33 | < 0,1 s | ~0 |
| naïve saisonnière | 3,85 | 1,14 | +0,11 | < 0,1 s | ~0 |
| moyenne saisonnière | 3,45 | 1,05 | −0,02 | < 0,1 s | ~0 |
| Holt-Winters | 3,11 | 0,94 | −0,09 | 39,5 s | 0,106 Wh |
| gradient boosting | 3,12 | 0,95 | −0,28 | 6,2 s | 0,019 Wh |
| **Chronos-Bolt small** | **2,85** | **0,87** | −0,26 | 49,4 s | 0,089 Wh |
| *oracle (vraie moyenne)* | *2,23* | *0,66* | *0,00* | | |

MASE par rayon :

| rayon | naïve sais. | moy. sais. | Holt-Winters | gradient boosting | Chronos | oracle |
|---|---|---|---|---|---|---|
| fitness | 1,27 | 1,08 | 1,05 | 1,00 | **0,98** | 0,72 |
| natation | 0,65 | 0,70 | 0,55 | 0,55 | **0,43** | 0,39 |
| randonnée | 0,83 | 0,72 | 0,66 | 0,67 | **0,61** | 0,52 |
| running | 1,10 | 0,87 | 0,77 | 0,82 | **0,74** | 0,62 |
| ski | 2,15 | 2,20 | 1,95 | 1,96 | **1,83** | 1,17 |
| vélo | 0,85 | 0,72 | 0,68 | 0,67 | **0,61** | 0,53 |

![Exemples de prévisions](results/exemples.png)

### Ce que montrent ces mesures

**1. Chronos, sans aucun entraînement sur nos données, est le meilleur partout.** Sa MAE est 8 % plus basse que celle de Holt-Winters, et il gagne dans les 6 rayons.

**2. L'oracle donne la vraie mesure du progrès.** Entre la meilleure méthode classique (3,11) et l'erreur minimale possible (2,23), il reste 0,88 article par jour. Chronos en comble 0,26, soit **29 % de l'écart**. Le reste est en grande partie du bruit que personne ne peut prévoir, mais pas seulement : il y a encore de la marge.

**3. Le coût reste raisonnable.** Chronos consomme un peu moins d'énergie que Holt-Winters (0,089 Wh contre 0,106), parce que Holt-Winters ajuste 48 modèles à chaque origine. Le gradient boosting est le plus sobre des bons modèles (0,019 Wh) : 5 fois moins d'énergie pour une précision proche de Holt-Winters.

**4. Chronos sous-estime un peu (biais −0,26).** On garde la **médiane** de ses quantiles. Or des ventes en nombre d'articles ont une distribution asymétrique : la médiane est sous la moyenne. Pour un planning, ce biais compte : prévoir trop bas, c'est manquer de personnel. Utiliser un quantile plus haut, ou la moyenne, le corrigerait.

**5. Le rayon ski est difficile pour tout le monde (MASE ≥ 1,8, même l'oracle à 1,17).** La fenêtre testée (septembre à décembre) couvre la reprise de la saison, alors que l'historique proche est plat. Et la MASE divise par l'erreur de la naïve saisonnière sur l'historique, qui est très faible l'été, quand on ne vend presque pas de ski.

**Reproductibilité :** avec la même graine, les erreurs sont identiques d'une machine à l'autre (vérifié sur deux environnements). Seuls les temps changent.

## Limites

- Données synthétiques : leur structure (saisonnalités, bruit de Poisson) est plus régulière que de vraies ventes. Pas de promotions, de météo ni de ruptures de stock.
- Chronos est utilisé tel quel, sans adaptation (fine-tuning) à nos séries. Un fine-tuning, ou une comparaison avec d'autres modèles de fondation (TimesFM, Moirai), sont les suites naturelles.
- 4 origines seulement, toutes en fin d'année : les écarts entre Holt-Winters et le gradient boosting (0,01 de MAE) ne sont pas significatifs.
- Sur CPU seulement.

## Auteur

Salifou Abdou Sakirou, Master CHPS (Calcul Haute Performance et Simulation), Université de Perpignan Via Domitia

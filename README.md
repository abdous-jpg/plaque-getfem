# Élasticité linéaire 2D avec GetFEM

Une plaque 30 × 10 en déformation plane, encastrée à gauche et à droite, chargée par une traction uniforme sur le bord haut. Résolution par éléments finis P1 avec [GetFEM](https://getfem.org) en Python, visualisation dans ParaView.

TP du module HPC-Mécanique, Master 2 CHPS, Université de Perpignan Via Domitia.

![Comparaison des deux matériaux](elasticite_comparaison.png)

## Le problème

Trouver le déplacement **u** = (u_x, u_y) sur Ω = [0,30] × [0,10] tel que :

- −div σ(**u**) = 0 dans Ω
- **u** = 0 sur les bords gauche et droit
- σ(**u**)·**n** = **g** = (0, −1) sur le bord haut
- σ(**u**)·**n** = 0 sur le bord bas

Loi de Hooke isotrope en déformation plane, avec deux matériaux :

| Cas | λ = μ | E = μ(2μ + 3λ)/(μ + λ) | ν = λ / (2(μ + λ)) |
|---|---|---|---|
| 1 | 4,8 | 12 | 0,25 |
| 2 | 48 | 120 | 0,25 |

## Discrétisation

- Maillage régulier : 30 × 10 carrés coupés en deux, soit 341 nœuds et 600 triangles
- Éléments de Lagrange P1 vectoriels : 682 degrés de liberté
- Intégration `IM_TRIANGLE(4)`
- Brique GetFEM `add_isotropic_linearized_elasticity_pstrain_brick`
- Conditions de Dirichlet imposées par multiplicateurs de Lagrange

## Résultats

| Cas | max \|u_x\| | flèche max \|u_y\| |
|---|---|---|
| λ = μ = 4,8 | 1,107 | 4,666 |
| λ = μ = 48 | 0,1107 | 0,4666 |

Le rapport des flèches vaut exactement 10. Le problème est linéaire : multiplier λ et μ par 10 divise le déplacement par 10. La forme de la déformée ne change pas, seule l'amplitude change.

## Lancer le calcul

```bash
pip install getfem numpy matplotlib
python3 elasticite.py
```

Le script écrit :

| Fichier | Contenu |
|---|---|
| `elasticite_lambda_4.8.vtu`, `elasticite_lambda_48.vtu` | solution finale, pour ParaView |
| `anim/lambda_*.pvd` | mise en charge de 0 à 100 %, 21 pas |
| `anim/charge_*.pvd` | flèches de la traction g |
| `elasticite_comparaison.png` | image finale des deux cas |
| `elasticite_animation.mp4` | animation (GIF si ffmpeg est absent) |

## Refaire la scène dans ParaView

1. Ouvrir `anim/lambda_4.8.pvd`, appliquer **Warp By Vector** (Vectors = Displacement), colorer par Displacement.
2. Ouvrir `anim/charge_4.8.pvd`, appliquer **Glyph** : Arrow, Orientation = g, Scale Array = g, Scale Factor = 3.5.
3. Même chose pour le cas 48, puis un filtre **Transform** (Translate = 40 0 0) sur la plaque et sur les flèches pour les placer à droite.
4. Bouton **Play** pour animer la mise en charge. File > Save Animation pour la vidéo.

## Licence

MIT

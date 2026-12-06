# Deep Learning : classification d'images et prévision boursière

Application web Streamlit à deux modules, développée avec PyTorch dans le cadre d'un TP de Deep Learning (Master 1 Data Science, Institut Saint Jean).

| Module | Tâche | Modèle retenu |
|---|---|---|
| Classification d'images | Reconnaître une lésion de la peau parmi 4 classes | MobileNetV3-Small pré-entraîné (ImageNet), figé, avec une couche de classification entraînée |
| Prévision boursière | Prévoir le cours de Netflix (NFLX) sur 20 jours de bourse | LSTM (2 couches de 64) entraîné sur les rendements quotidiens |

## Données

- **Images** : jeu Kaggle [Skin Cancer Detection](https://www.kaggle.com/datasets/jaiahuja/skin-cancer-detection). Seules les 4 premières classes par ordre alphabétique sont utilisées : kératose actinique, carcinome basocellulaire, dermatofibrome et mélanome. Au total, 1 087 images, ramenées à 96 × 96 pixels.
- **Cours boursiers** : clôtures ajustées de NFLX via `yfinance`, du 04/01/2016 au 04/12/2026 (2 747 jours de bourse). Le fractionnement 10-pour-1 de novembre 2025 est pris en compte.

## Résultats

### Classification d'images

Validation croisée stratifiée à 5 plis sur 1 023 images, puis évaluation unique sur un jeu de test de 64 images (16 par classe).

| Modèle | Paramètres entraînés | Accuracy équilibrée (validation croisée) | F1 macro (validation croisée) | Accuracy équilibrée (test) |
|---|---:|---:|---:|---:|
| CNN de base | 1 203 876 | 61,2 % | 60,1 % | 48,4 % |
| CNN régularisé | 32 644 | 67,8 % | 60,2 % | 62,5 % |
| **MobileNetV3-Small (retenu)** | **2 308** | **78,2 %** | **74,7 %** | **70,3 %** |

Le transfert d'apprentissage améliore nettement les résultats et réduit les écarts entre les classes (rappel minimal de 73,7 %).

### Prévision boursière

- Sur la période de test, le LSTM ne fait pas mieux qu'un modèle naïf (prix de demain = prix d'aujourd'hui) : erreur moyenne à 1 jour de 1,41 $ contre 1,40 $, et sens de variation correct dans 47,3 % des cas. C'est cohérent avec l'hypothèse d'efficience des marchés.
- L'intervalle de confiance à 95 % (± 1,96 · σ · √h) est fiable : 96 % des prix réels de la période de test y tombent.

## Structure du projet

```
├── application/
│   ├── home.py               # application Streamlit
│   └── requirements.txt      # dépendances pour le déploiement
├── data/
│   ├── Test/                 # images de test (4 classes utilisées)
│   └── processed/            # images préparées (skin_96.npz) et cours NFLX (nflx_cloture.csv)
├── image_classification/     # notebooks du module 1
├── stock_prediction/         # notebooks du module 2
├── models/                   # poids des modèles et résultats (JSON, CSV)
├── .streamlit/config.toml    # thème de l'application
└── pyproject.toml            # environnement local (uv)
```

Ordre d'exécution des notebooks :

1. `image_classification` : exploration, preprocessing, cnn_baseline, cnn_baseline_cv, regularisation, regularisation_cv, transfer, comparaison.
2. `stock_prediction` : donnees, lstm, prevision.

## Lancer le projet en local

```bash
uv sync
uv run streamlit run application/home.py
```

Pour ré-entraîner les modèles d'images, télécharger le jeu Kaggle et placer les dossiers `Train` et `Test` dans `data/`. Le dossier `data/Train` n'est pas versionné en raison de sa taille.

## Limites

- Jeu d'images réduit (1 087 images) et basse résolution (96 × 96).
- Les images de certaines classes proviennent de sources différentes (formats variés), ce qui peut biaiser l'apprentissage.
- La classification ne constitue pas un diagnostic médical et la prévision n'est pas un conseil d'investissement.

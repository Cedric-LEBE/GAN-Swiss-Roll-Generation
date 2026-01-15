## Description

Ce projet implémente un GAN (Generative Adversarial Network) pour générer des données 2D basées sur le dataset Swiss Roll. Le GAN est composé de deux réseaux de neurones qui s'entraînent de manière adversariale :

- **Générateur** : Crée des échantillons synthétiques à partir de bruit aléatoire
- **Discriminateur** : Distingue les échantillons réels des échantillons générés

## Installation

### Prérequis
- Python >= 3.8
- pip ou conda

### Création de l'environnement virtuel

```bash
# Avec venv (pip)
python3 -m venv .venv

# Activation de l'environnement
# Sur macOS/Linux :
source .venv/bin/activate
# Sur Windows :
# venv\Scripts\activate

# Ou avec conda
conda create -n gan_env python=3.8
conda activate gan_env
```

### Installation des dépendances

```bash
# Avec pip
pip install -e .

# Ou installer les dépendances directement
pip install torch scikit-learn matplotlib numpy

# Ou avec conda
conda install pytorch scikit-learn matplotlib numpy -c pytorch
```

## Utilisation

Exécuter le script principal :

```bash
python gsrg.py
```

## Architecture

### Générateur
- Input : Vecteur de bruit aléatoire (dimension 2)
- Structure : 2 → 128 → 128 → 2
- Activations : ReLU
- Output : Échantillons générés (dimension 2)

### Discriminateur
- Input : Échantillons réels ou générés (dimension 2)
- Structure : 2 → 128 → 128 → 1
- Activations : LeakyReLU (0.2)
- Output : Probabilité que l'échantillon soit réel (Sigmoid)

## Hyperparamètres

- **Epochs** : 5
- **Batch size** : 128
- **Learning rate** : 0.0002
- **Optimizer** : Adam (betas=(0.5, 0.999))
- **Loss function** : Binary Cross Entropy (BCE)

## Entraînement

Le processus d'entraînement alterne entre :

1. **Entraînement du discriminateur** :
   - Maximiser la capacité à distinguer les vrais échantillons (label = 1) des faux (label = 0)
   
2. **Entraînement du générateur** :
   - Minimiser la capacité du discriminateur à détecter les faux échantillons
   - Le générateur cherche à tromper le discriminateur

## Résultats

Le script génère deux visualisations :
- **Scatter plot** : Distribution des échantillons générés
- **Histogram 2D** : Densité de probabilité des échantillons générés

Les échantillons générés devraient approximer la forme du Swiss Roll après l'entraînement.

## Structure du Projet

```
GAN-Swiss-Roll-Generation/
├── gsrg.py  # Script principal
├── pyproject.toml           # Configuration du projet
└── README.md                # Documentation
```

## Notes

- Le code utilise automatiquement le GPU si disponible (CUDA)
- Le dataset Swiss Roll contient 10 000 échantillons avec un bruit de 0.3
- Les échantillons sont normalisés par un facteur de 10


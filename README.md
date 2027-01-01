# XAI TP1 : interprétabilité d'un LLM, attention contre LIME

Travail individuel de TP pour le cours **Explainable AI** (EIGSI, CASA - Semestre 9).
Auteur : **BONGA TCHINGA Jose**

Ce dépôt étudie pourquoi `Qwen/Qwen2.5-0.5B` prédit le token suivant après le prompt
« Quelle est la capitale du Maroc ? Est-ce Rabat ou Casablanca ? La capitale est »,
en comparant deux méthodes : l'attention de la dernière couche (boîte blanche) et LIME
(boîte noire).

## Résultats clés

| Élément | Valeur |
|---|---|
| Token prédit (top 1) | `" Rab"` (id 35724), probabilité **0,8254** |
| Top 5 | `" Rab"` 0,8254, `" toujours"` 0,0129, `" le"` 0,0126, `" la"` 0,0104, `" Cas"` 0,0100 |
| Attention | 24 couches, forme `[1, 14 têtes, 24, 24]` |
| Cache KV | 24 couches, clé et valeur de forme `[1, 2 têtes KV, 24, 64]` |
| Attention, principaux sous-tokens | `" est"` 20,3 %, `" Rab"` 15,5 %, `" Cas"` 12,4 % |
| LIME, principaux mots | `est` +0,189, `Quelle` +0,150, `Rabat` +0,137, `La` +0,109, `ou` -0,086 |
| Coût de l'attention | 33,8 ms en moyenne (20 mesures sur Tesla T4) |
| Coût de LIME | 305 ms pour 100 séquences (7 passes batchées sur GPU) |

Lecture : l'attention met en évidence l'auto-attention du dernier token, puis les deux
candidats présents dans la question (`Rabat` et `Casablanca`, quasi à égalité). LIME
retrouve aussi le rôle de `est`, de `Rabat` et de la forme interrogative. Les deux
méthodes se recoupent sur l'essentiel mais ne mesurent pas la même chose : l'attention
est une observation interne d'une seule passe, LIME une approximation locale par
perturbations.

## Contenu du dépôt

```text
.
├── notebooks/
│   └── TP1_XAI_Bonga_Tchinga_Jose.ipynb   # notebook exécuté, sorties et figures intégrées
├── report/
│   ├── Rapport_TP1_XAI_Bonga_Tchinga_Jose.pdf
│   ├── rapport_XAI.html                    # source du rapport
│   └── figs/attention.png, lime.png
├── figures/                                # figures seules
├── src/run.py                              # script d'exécution sur Kaggle (GPU T4)
└── requirements.txt
```

## Notebook et lien Colab

Le notebook est accessible en lecture sur Google Colab, avec le code exécuté et les
graphiques visibles :

https://colab.research.google.com/drive/11ZmHzbepmrXxnTTRW2Puy5liUPhXsaW_

## Reproduire l'expérience

```bash
pip install -r requirements.txt
python src/run.py
```

Le script est prévu pour un environnement avec GPU (`/kaggle/working/results` par
défaut) mais les chemins de sortie peuvent être adaptés. Le notebook contient la même
démarche, cellule par cellule, avec les réponses rédigées dans la cellule Markdown finale.

Matériel utilisé : NVIDIA Tesla T4, `torch` CUDA, `transformers` avec
`attn_implementation="eager"`.

## Auteur

**BONGA TCHINGA Jose**

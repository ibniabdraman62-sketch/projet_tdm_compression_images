# Système intelligent de compression d’images

## Présentation
Ce projet met en place un système intelligent de compression d’images basé sur une architecture multi-agents.

Le système :
- extrait des caractéristiques d’une image,
- interroge un LLM pour recommander un format et une qualité,
- compresse l’image dans plusieurs formats,
- évalue la qualité de la compression,
- génère des rapports JSON individuels et globaux.

## Architecture

### Composants principaux
- **n8n** : orchestration du pipeline
- **Google Gemini** : agent de décision IA
- **FastAPI** : exposition des agents Python en API locale
- **Python** : extraction, compression, évaluation, batch expérimental

### Pipeline n8n
- Déclencheur manuel
- Entrée de l’image
- Préparation des caractéristiques
- Agent de décision IA
- Analyse de la réponse IA
- Agent de compression API
- Agent d’évaluation API
- Rapport final JSON

## Structure du projet
```text
projet_tdm/
├── agents/
│   └── api_agents.py
├── data/
│   └── output/
├── dataset/
│   ├── documents/
│   ├── graphiques/
│   ├── photos/
│   └── screenshots/
├── results/
│   ├── documents/
│   ├── graphiques/
│   ├── photos/
│   ├── screenshots/
│   ├── global_reports.json
│   └── global_reports_v2.json
└── README.md
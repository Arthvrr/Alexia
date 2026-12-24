# Alexia

Assistante vocale personnelle, en français, qui tourne entièrement en local.

## Installation

Il faut [Ollama](https://ollama.com) et Python 3.

```bash
ollama pull llama3:latest
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Lancement

```bash
source .venv/bin/activate
python main.py
```

## Étapes

- [x] Conversation écrite (Ollama)
- [x] Micro (Whisper)
- [x] Voix (Piper ou Supertonic)
- [ ] Mot d'éveil
- [ ] Outils : minuteur, météo, recherche web

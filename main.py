"""Étape 3 : parler à Alexia au micro ; elle répond à voix haute."""

import httpx  # installé avec ollama, qui s'en sert pour communiquer
import ollama
import sounddevice as sd

from bouche import Bouche, en_phrases
from cerveau import Cerveau
from oreilles import Oreilles


def demander(oreilles):
    """Renvoie la question d'Arthur, écrite au clavier ou dite au micro."""
    question = input("Toi : ").strip()
    if question:
        return question

    try:
        question = oreilles.ecouter()
    except (RuntimeError, sd.PortAudioError) as erreur:
        print(f"Problème de micro : {erreur}\n")
        return ""
    print(f"Toi (voix) : {question}" if question else "Je n'ai rien entendu.\n")
    return question


def afficher(morceaux):
    """Affiche chaque morceau de texte, puis le laisse continuer son chemin."""
    for texte in morceaux:
        print(texte, end="", flush=True)
        yield texte


def repondre(alexia, bouche, question):
    """Affiche et prononce la réponse d'Alexia au fur et à mesure."""
    print("Alexia : ", end="", flush=True)
    try:
        for phrase in en_phrases(afficher(alexia.repondre(question))):
            bouche.dire(phrase)
        bouche.attendre()
    except KeyboardInterrupt:
        bouche.taire()
        print(" [coupée]", end="")
    except ollama.ResponseError as erreur:
        if erreur.status_code == 404:
            print(f"modèle absent. Lance : ollama pull {alexia.modele}", end="")
        else:
            print(f"erreur d'Ollama : {erreur.error}", end="")
    except httpx.TransportError:
        print("Ollama ne répond pas. Ouvre l'application Ollama.", end="")
    print("\n")


def main():
    print("Alexia se réveille (plus long la première fois)...")
    alexia = Cerveau()
    oreilles = Oreilles()
    bouche = Bouche()
    print("Prête ! Entrée pour parler, ou écris ta question. « quitter » pour arrêter.")
    print("Ctrl+C pendant une réponse lui coupe la parole.\n")

    while True:
        try:
            question = demander(oreilles)
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if question.lower().strip(" .!") in {"quitter", "quit", "exit"}:
            break
        if question:
            repondre(alexia, bouche, question)

    print("À bientôt !")


if __name__ == "__main__":
    main()

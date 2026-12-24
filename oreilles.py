"""Les oreilles d'Alexia : enregistre le micro et transforme la voix en texte."""

import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel

MODELE = "small"  # "base" est plus rapide, "medium" plus précis mais plus lent
FREQUENCE = 16_000  # Whisper attend 16 000 mesures du son par seconde


class Oreilles:
    def __init__(self, modele=MODELE):
        # int8 : calculs simplifiés, plus rapides et moins gourmands en mémoire.
        options = {"device": "cpu", "compute_type": "int8"}
        try:
            # D'abord sur le disque, sans aucune connexion à internet...
            self.whisper = WhisperModel(modele, local_files_only=True, **options)
        except FileNotFoundError:
            # ... et au premier lancement seulement, on télécharge.
            self.whisper = WhisperModel(modele, **options)
        self._reveiller_micro()

    def _reveiller_micro(self):
        """Ouvre le micro un instant : au tout début, le Mac n'envoie que du silence."""
        try:
            with sd.InputStream(samplerate=FREQUENCE, channels=1):
                sd.sleep(500)
        except sd.PortAudioError:
            pass  # l'erreur s'affichera quand Arthur voudra parler

    def enregistrer(self):
        """Enregistre le micro jusqu'à ce qu'on appuie sur Entrée."""
        blocs = []

        # sounddevice appelle cette fonction plusieurs fois par seconde,
        # avec le petit bout de son qui vient d'arriver.
        def recevoir(bloc, nb_mesures, temps, statut):
            blocs.append(bloc.copy())

        with sd.InputStream(
            samplerate=FREQUENCE, channels=1, dtype="float32", callback=recevoir
        ):
            input("[micro ouvert] Parle, puis appuie sur Entrée. ")

        if not blocs:
            return np.zeros(0, dtype="float32")
        return np.concatenate(blocs)[:, 0]

    def transcrire(self, son):
        """Renvoie le texte prononcé, ou une chaîne vide si personne n'a parlé."""
        segments, _ = self.whisper.transcribe(
            son,
            language="fr",  # None pour détecter la langue automatiquement
            vad_filter=True,  # retire les silences, où Whisper invente parfois du texte
        )
        return " ".join(segment.text.strip() for segment in segments)

    def ecouter(self):
        son = self.enregistrer()
        # Quand macOS bloque le micro, il n'y a pas d'erreur : juste un silence parfait.
        if not son.any():
            raise RuntimeError(
                "aucun son reçu. Réessaie ; si ça continue, vérifie que ton terminal est "
                "autorisé dans Réglages Système > Confidentialité et sécurité > Microphone."
            )
        return self.transcrire(son)

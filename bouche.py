"""La bouche d'Alexia : transforme le texte en voix et le joue sur les haut-parleurs."""

import os
import queue
import re
import threading
from pathlib import Path

import certifi
import sounddevice as sd
from piper_tts import PiperVoice
from piper_tts.download_voices import download_voice

VOIX = "fr_FR-siwis-medium"
DOSSIER = Path(__file__).parent / "voix"
FIN_DE_PHRASE = re.compile(r"(?<=[.!?…:;])\s+|\n+")


def en_phrases(morceaux):
    """Regroupe les petits morceaux du modèle en phrases entières.

    Piper a besoin de la phrase complète pour trouver la bonne intonation.
    """
    attente = ""
    for morceau in morceaux:
        attente += morceau
        # Tout sauf le dernier bout est une phrase finie.
        *phrases, attente = FIN_DE_PHRASE.split(attente)
        yield from phrases
    yield attente


class Bouche:
    def __init__(self, voix=VOIX):
        fichier = DOSSIER / f"{voix}.onnx"
        if not fichier.exists():
            DOSSIER.mkdir(exist_ok=True)
            # Certains Python sur Mac n'ont pas de certificats pour le HTTPS :
            # on indique ceux du paquet certifi, déjà installé avec ollama.
            os.environ.setdefault("SSL_CERT_FILE", certifi.where())
            download_voice(voix, DOSSIER)
        self.piper = PiperVoice.load(fichier)

        # La voix tourne dans un thread à part : Alexia prononce la première
        # phrase pendant que le modèle écrit encore la suite.
        self.a_dire = queue.Queue()
        self.coupee = threading.Event()
        threading.Thread(target=self._parler, daemon=True).start()

    def dire(self, phrase):
        """Ajoute une phrase à la file d'attente, sans bloquer."""
        phrase = re.sub(r"[*#`_]", "", phrase).strip()  # restes de Markdown
        if phrase:
            self.a_dire.put(phrase)

    def attendre(self):
        """Bloque jusqu'à ce que tout ait été prononcé."""
        self.a_dire.join()

    def taire(self):
        """Coupe la parole à Alexia et oublie les phrases en attente."""
        self.coupee.set()
        self.a_dire.join()
        self.coupee.clear()

    def _parler(self):
        while True:
            phrase = self.a_dire.get()
            try:
                if not self.coupee.is_set():
                    self._jouer(phrase)
            except sd.PortAudioError as erreur:
                print(f"\n[problème de haut-parleur : {erreur}]")
            finally:
                self.a_dire.task_done()

    def _jouer(self, phrase):
        for son in self.piper.synthesize(phrase):
            bloc = son.sample_rate // 10  # 0,1 s : on peut la couper à tout moment
            with sd.OutputStream(
                samplerate=son.sample_rate, channels=1, dtype="float32"
            ) as sortie:
                for debut in range(0, len(son.audio_float_array), bloc):
                    if self.coupee.is_set():
                        return
                    sortie.write(son.audio_float_array[debut : debut + bloc])

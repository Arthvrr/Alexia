"""La bouche d'Alexia : transforme le texte en voix et le joue sur les haut-parleurs."""

import queue
import re
import ssl
import tarfile
import threading
from pathlib import Path
from urllib.request import urlopen

import certifi
import numpy as np
import sherpa_onnx
import sounddevice as sd
from piper_tts import PiperVoice
from piper_tts.config import SynthesisConfig

# "jessica" ou "pierre" (Piper), ou un numéro de Supertonic :
# 0 à 4 pour les voix féminines, 5 à 9 pour les masculines.
VOIX = "jessica"
VITESSE = 1.2  # 0.9 pour parler plus lentement, 1.1 plus vite

# Deux modèles de voix gratuits, qui tournent sur le Mac.
SUPERTONIC = "sherpa-onnx-supertonic-3-tts-int8-2026-05-11"
PIPER = "vits-piper-fr_FR-upmc-medium"
VOIX_PIPER = {"jessica": 0, "pierre": 1}
ADRESSE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models"
DOSSIER = Path(__file__).parent / "voix"
FIN_DE_PHRASE = re.compile(r"(?<=[.!?…:;])\s+|\n+")


def en_phrases(morceaux):
    """Regroupe les petits morceaux du modèle en phrases entières.

    La voix a besoin de la phrase complète pour trouver la bonne intonation.
    """
    attente = ""
    for morceau in morceaux:
        attente += morceau
        # Tout sauf le dernier bout est une phrase finie.
        *phrases, attente = FIN_DE_PHRASE.split(attente)
        yield from phrases
    yield attente


def pour_l_oral(phrase):
    """Réécrit ce que la voix lirait mal."""
    phrase = re.sub(r"[*#`_]", "", phrase)  # restes de Markdown
    phrase = re.sub(r"\b(\d{1,2}):(\d{2})\b", r"\1 heures \2", phrase)  # 14:30
    phrase = re.sub(r"(\d)[.,](\d)", r"\1 virgule \2", phrase)  # 3,14
    phrase = re.sub(r"\s*°C?", " degrés", phrase)  # 21°C
    return phrase.strip()


def telecharger(nom):
    """Renvoie le dossier du modèle, en le téléchargeant la première fois."""
    dossier = DOSSIER / nom
    if not dossier.exists():
        # On renomme seulement à la fin : un téléchargement interrompu sera refait.
        temporaire = DOSSIER / "telechargement"
        temporaire.mkdir(parents=True, exist_ok=True)
        # certifi fournit les certificats HTTPS, absents de certains Python sur Mac.
        certificats = ssl.create_default_context(cafile=certifi.where())
        with urlopen(f"{ADRESSE}/{nom}.tar.bz2", context=certificats) as reponse:
            with tarfile.open(fileobj=reponse, mode="r|bz2") as archive:
                archive.extractall(temporaire, filter="data")
        (temporaire / nom).rename(dossier)
        temporaire.rmdir()
    return dossier


class Piper:
    """Les voix « jessica » et « pierre »."""

    def __init__(self, voix):
        self.voix = PiperVoice.load(telecharger(PIPER) / "fr_FR-upmc-medium.onnx")
        self.reglages = SynthesisConfig(
            speaker_id=VOIX_PIPER[voix],
            length_scale=1 / VITESSE,  # Piper règle la durée, donc l'inverse
        )

    def synthetiser(self, phrase):
        """Renvoie le son et sa fréquence (nombre de mesures par seconde)."""
        sons = [s.audio_float_array for s in self.voix.synthesize(phrase, self.reglages)]
        return np.concatenate(sons), self.voix.config.sample_rate


class Supertonic:
    """Les voix numérotées de 0 à 9."""

    def __init__(self, voix):
        dossier = telecharger(SUPERTONIC)
        fichiers = sherpa_onnx.OfflineTtsSupertonicModelConfig(
            duration_predictor=str(dossier / "duration_predictor.int8.onnx"),
            text_encoder=str(dossier / "text_encoder.int8.onnx"),
            vector_estimator=str(dossier / "vector_estimator.int8.onnx"),
            vocoder=str(dossier / "vocoder.int8.onnx"),
            tts_json=str(dossier / "tts.json"),
            unicode_indexer=str(dossier / "unicode_indexer.bin"),
            voice_style=str(dossier / "voice.bin"),
        )
        modele = sherpa_onnx.OfflineTtsModelConfig(supertonic=fichiers, num_threads=4)
        self.voix = sherpa_onnx.OfflineTts(sherpa_onnx.OfflineTtsConfig(model=modele))

        self.reglages = sherpa_onnx.GenerationConfig()
        self.reglages.sid = voix
        self.reglages.speed = VITESSE
        self.reglages.num_steps = 8  # plus d'étapes : plus naturel, mais plus lent
        self.reglages.extra = {"lang": "fr"}

    def synthetiser(self, phrase):
        """Renvoie le son et sa fréquence (nombre de mesures par seconde)."""
        son = self.voix.generate(phrase, self.reglages)
        return np.array(son.samples, dtype="float32"), son.sample_rate


class Bouche:
    def __init__(self, voix=VOIX):
        self.modele = Piper(voix) if voix in VOIX_PIPER else Supertonic(voix)

        # Deux threads travaillent à la chaîne : l'un transforme les phrases en son,
        # l'autre les joue. La phrase suivante se prépare donc pendant qu'Alexia parle.
        self.a_preparer = queue.Queue()
        self.a_jouer = queue.Queue()
        self.coupee = threading.Event()
        threading.Thread(target=self._preparer, daemon=True).start()
        threading.Thread(target=self._jouer, daemon=True).start()

    def dire(self, phrase):
        """Ajoute une phrase à la file d'attente, sans bloquer."""
        phrase = pour_l_oral(phrase)
        if re.search(r"\w", phrase):  # rien à dire pour « ... » ou un emoji seul
            self.a_preparer.put(phrase)

    def attendre(self):
        """Bloque jusqu'à ce que tout ait été prononcé."""
        self.a_preparer.join()
        self.a_jouer.join()

    def taire(self):
        """Coupe la parole à Alexia et oublie les phrases en attente."""
        self.coupee.set()
        self.attendre()
        self.coupee.clear()

    def _preparer(self):
        while True:
            phrase = self.a_preparer.get()
            if not self.coupee.is_set():
                self.a_jouer.put(self.modele.synthetiser(phrase))
            self.a_preparer.task_done()

    def _jouer(self):
        while True:
            mesures, frequence = self.a_jouer.get()
            try:
                self._envoyer_aux_haut_parleurs(mesures, frequence)
            except sd.PortAudioError as erreur:
                print(f"\n[problème de haut-parleur : {erreur}]")
            finally:
                self.a_jouer.task_done()

    def _envoyer_aux_haut_parleurs(self, mesures, frequence):
        bloc = frequence // 10  # 0,1 s : on peut la couper à tout moment
        with sd.OutputStream(
            samplerate=frequence, channels=1, dtype="float32"
        ) as sortie:
            for debut in range(0, len(mesures), bloc):
                if self.coupee.is_set():
                    return
                sortie.write(mesures[debut : debut + bloc])

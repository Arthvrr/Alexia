"""Le cerveau d'Alexia : envoie la conversation à Ollama et récupère la réponse."""

from datetime import datetime

import ollama

MODELE = "llama3:latest"
MESSAGES_GARDES = 20  # 10 échanges : au-delà, on oublie les plus anciens

CONSIGNES = """Tu es Alexia, l'assistante vocale d'Arthur.
Tes réponses seront lues à voix haute : réponds en une à trois phrases courtes,
sans liste, sans emoji et sans mise en forme Markdown.
Réponds en français, sauf si on te parle dans une autre langue.
Tutoie Arthur et parle de toi au féminin. Ne commence pas tes réponses par son prénom.
Réponds directement avec tes connaissances en histoire, sciences ou culture générale.
Seules les informations en direct te manquent (météo, actualités, résultats sportifs) :
dans ce cas seulement, dis que tu ne peux pas encore les consulter."""


class Cerveau:
    def __init__(self, modele=MODELE):
        self.modele = modele
        # Le modèle n'a aucune mémoire : on lui renvoie l'historique à chaque fois.
        self.historique = []

    def _consignes(self):
        # Recalculé à chaque question, car Alexia restera allumée plusieurs jours.
        maintenant = datetime.now().strftime("%d/%m/%Y, %H:%M")
        return {
            "role": "system",
            "content": f"{CONSIGNES}\nDate et heure actuelles : {maintenant}.",
        }

    def repondre(self, question):
        """Donne la réponse morceau par morceau, au fur et à mesure.

        C'est un générateur (yield) : la voix pourra ainsi commencer à parler
        avant que le modèle ait fini d'écrire.
        """
        message = {"role": "user", "content": question}
        flux = ollama.chat(
            model=self.modele,
            messages=[self._consignes(), *self.historique, message],
            stream=True,
            keep_alive="30m",  # garde le modèle en mémoire entre deux questions
            think=False,  # répondre tout de suite, sans longue réflexion silencieuse
        )

        reponse = ""
        for morceau in flux:
            texte = morceau.message.content or ""
            reponse += texte
            yield texte

        # On n'arrive ici que si la réponse est complète : une réponse
        # interrompue ne pollue donc pas l'historique.
        self.historique += [message, {"role": "assistant", "content": reponse}]
        self.historique = self.historique[-MESSAGES_GARDES:]

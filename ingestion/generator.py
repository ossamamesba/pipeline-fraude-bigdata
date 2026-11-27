"""
Générateur de transactions bancaires simulées (avec fraudes).

Provenance des données : données 100 % synthétiques produites par ce script
(graine fixe => reproductible). Aucune donnée personnelle réelle, pas de
contrainte de licence. Le comportement frauduleux est inspiré des signaux
classiques décrits dans la littérature (montant inhabituel, transaction de nuit,
à l'étranger, carte non présente, rafale de transactions...).

Un événement = une transaction par carte bancaire.
  - identifiant : transaction_id (UUID)
  - horodatage  : event_time (ISO 8601, UTC)
  - cible       : is_fraud (0/1) -> connue a posteriori (retour client / banque).
                  Dans le flux temps réel elle n'est utilisée QUE pour le suivi
                  de la qualité, jamais comme variable explicative.
"""
import math
import random
import uuid
from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone

CATEGORIES = ["grocery", "restaurant", "fuel", "pharmacy", "fashion",
              "electronics", "travel", "online_gaming", "jewelry", "transfer"]
NORMAL_CAT_W = [30, 18, 12, 8, 10, 6, 5, 3, 2, 6]
FRAUD_CAT_W = [4, 4, 3, 2, 8, 22, 12, 18, 14, 13]

CHANNELS = ["pos", "contactless", "online", "atm"]
NORMAL_CH_W = [40, 30, 25, 5]
FRAUD_CH_W = [10, 5, 70, 15]

COUNTRIES = ["FR", "ES", "IT", "DE", "BE", "GB", "US", "MA", "NG", "CN", "BR", "RU"]
FAR_COUNTRIES = ["US", "NG", "CN", "BR", "RU"]


class TransactionGenerator:
    def __init__(self, n_customers=2000, fraud_rate=0.025, seed=42):
        self.rng = random.Random(seed)
        self.fraud_rate = fraud_rate
        # Profil client (connu de la banque au moment de la transaction)
        self.customers = []
        for i in range(n_customers):
            home = self.rng.choices(["FR", "MA", "BE", "ES"], [80, 10, 5, 5])[0]
            avg = round(math.exp(self.rng.gauss(3.6, 0.6)), 2)  # ~37 EUR médian
            self.customers.append({"id": f"C{i:05d}", "home": home, "avg": avg})
        # Historique récent par client pour calculer tx_count_24h
        self.history = defaultdict(deque)

    def _tx_count_24h(self, cid, ts):
        q = self.history[cid]
        limit = ts - timedelta(hours=24)
        while q and q[0] < limit:
            q.popleft()
        return len(q)

    def next(self, ts: datetime) -> dict:
        r = self.rng
        cust = r.choice(self.customers)
        hour = ts.hour
        # La fraude est plus fréquente la nuit (0h-5h)
        p_fraud = self.fraud_rate * (2.5 if hour < 6 else 0.8)
        fraud = r.random() < p_fraud

        if fraud:
            cat = r.choices(CATEGORIES, FRAUD_CAT_W)[0]
            channel = r.choices(CHANNELS, FRAUD_CH_W)[0]
            foreign = r.random() < 0.55
            ratio = math.exp(r.gauss(1.3, 0.9))            # montant souvent élevé
            burst = r.random() < 0.45                        # rafale de transactions
        else:
            cat = r.choices(CATEGORIES, NORMAL_CAT_W)[0]
            channel = r.choices(CHANNELS, NORMAL_CH_W)[0]
            foreign = r.random() < (0.30 if cat == "travel" else 0.05)
            ratio = math.exp(r.gauss(0.0, 0.55))
            burst = r.random() < 0.03

        if foreign:
            choices = FAR_COUNTRIES if (fraud and r.random() < 0.6) else COUNTRIES
            country = r.choice([c for c in choices if c != cust["home"]])
        else:
            country = cust["home"]

        if country == cust["home"]:
            dist = abs(r.gauss(8, 15))
        elif country in FAR_COUNTRIES:
            dist = r.uniform(3000, 11000)
        else:
            dist = r.uniform(300, 2500)

        card_present = channel in ("pos", "contactless", "atm")
        if channel == "atm":
            cat = "transfer" if r.random() < 0.3 else cat
        amount = round(max(1.0, cust["avg"] * ratio), 2)

        count = self._tx_count_24h(cust["id"], ts)
        if burst:
            count += r.randint(4, 12)
        self.history[cust["id"]].append(ts)

        # ~1 % de bruit sur les labels (erreurs de déclaration)
        label = int(fraud)
        if r.random() < 0.01:
            label = 1 - label if r.random() < 0.15 else label

        return {
            "transaction_id": str(uuid.UUID(int=r.getrandbits(128))),
            "event_time": ts.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z",
            "customer_id": cust["id"],
            "amount": amount,
            "customer_avg_amount": cust["avg"],
            "merchant_category": cat,
            "channel": channel,
            "country": country,
            "home_country": cust["home"],
            "distance_from_home_km": round(dist, 1),
            "card_present": int(card_present),
            "tx_count_24h": count,
            "is_fraud": label,
        }


def history_timestamps(n, days=30, end=None):
    """Horodatages régulièrement espacés sur les `days` derniers jours."""
    end = end or datetime.now(timezone.utc)
    start = end - timedelta(days=days)
    step = (end - start) / n
    for i in range(n):
        yield start + step * i

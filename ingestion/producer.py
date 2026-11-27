"""
Producteur Kafka : publie des transactions JSON dans le topic `transactions`.

Deux modes :
  --mode history : publie rapidement N transactions horodatées sur les 30
                   derniers jours (constitution de l'historique HDFS).
  --mode live    : publie en continu des transactions horodatées "maintenant"
                   au débit --rate (événements/seconde) -> voie chaude.

Clé du message = customer_id (toutes les transactions d'un client vont dans
la même partition => ordre conservé par client).
"""
import argparse
import json
import os
import time
from datetime import datetime, timezone

from confluent_kafka import Producer

from generator import TransactionGenerator, history_timestamps


def delivery_report(err, msg):
    if err is not None:
        print(f"[ERREUR] livraison échouée : {err}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["history", "live"], default="live")
    p.add_argument("--count", type=int, default=200_000, help="nb d'événements (history)")
    p.add_argument("--days", type=int, default=30, help="profondeur de l'historique")
    p.add_argument("--rate", type=float, default=5.0, help="événements/s (live)")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    bootstrap = os.getenv("KAFKA_BOOTSTRAP", "kafka:9092")
    topic = os.getenv("KAFKA_TOPIC", "transactions")
    producer = Producer({
        "bootstrap.servers": bootstrap,
        "acks": "all",
        "linger.ms": 20,
        "compression.type": "lz4",
        "enable.idempotence": True,
    })
    # Graine différente en live pour ne pas rejouer exactement l'historique
    gen = TransactionGenerator(seed=args.seed if args.mode == "history" else args.seed + 1000)

    def send(evt):
        while True:
            try:
                producer.produce(topic, key=evt["customer_id"],
                                 value=json.dumps(evt), callback=delivery_report)
                break
            except BufferError:
                producer.poll(0.5)  # file locale pleine : on attend
        producer.poll(0)

    if args.mode == "history":
        t0 = time.time()
        for i, ts in enumerate(history_timestamps(args.count, args.days), 1):
            send(gen.next(ts))
            if i % 20_000 == 0:
                print(f"{i}/{args.count} événements publiés")
        producer.flush()
        print(f"Historique publié : {args.count} événements en {time.time() - t0:.1f}s")
    else:
        print(f"Mode live : {args.rate} évt/s vers {topic}@{bootstrap} (Ctrl+C pour arrêter)")
        n = 0
        try:
            while True:
                evt = gen.next(datetime.now(timezone.utc))
                send(evt)
                n += 1
                if n % 100 == 0:
                    print(f"{n} événements live publiés")
                time.sleep(1.0 / args.rate)
        except KeyboardInterrupt:
            pass
        finally:
            producer.flush()


if __name__ == "__main__":
    main()

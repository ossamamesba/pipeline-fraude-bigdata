# Image Spark officielle Apache (Spark 3.5.3, Scala 2.12, Java 17, Python 3)
FROM apache/spark:3.5.3-scala2.12-java17-python3-ubuntu

USER root

# numpy est requis par pyspark.ml (côté driver ET executors)
RUN pip install --no-cache-dir numpy==1.26.4

# Connecteur Kafka pour Structured Streaming, intégré dans l'image
# (pas de téléchargement au lancement => reproductible et hors-ligne)
ARG MVN=https://repo1.maven.org/maven2
RUN cd /opt/spark/jars && \
    wget -q ${MVN}/org/apache/spark/spark-sql-kafka-0-10_2.12/3.5.3/spark-sql-kafka-0-10_2.12-3.5.3.jar && \
    wget -q ${MVN}/org/apache/spark/spark-token-provider-kafka-0-10_2.12/3.5.3/spark-token-provider-kafka-0-10_2.12-3.5.3.jar && \
    wget -q ${MVN}/org/apache/kafka/kafka-clients/3.4.1/kafka-clients-3.4.1.jar && \
    wget -q ${MVN}/org/apache/commons/commons-pool2/2.11.1/commons-pool2-2.11.1.jar

COPY spark-defaults.conf /opt/spark/conf/spark-defaults.conf

ENV PATH="/opt/spark/bin:/opt/spark/sbin:${PATH}" \
    PYTHONPATH="/opt/app/common" \
    HADOOP_USER_NAME=root

WORKDIR /opt/app

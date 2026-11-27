FROM python:3.11.10-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY generator.py producer.py ./
ENTRYPOINT ["python", "-u", "producer.py"]
CMD ["--mode", "live", "--rate", "5"]

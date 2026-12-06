FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_DIR=/home/ma-user/models

# Huawei ModelArts: GID 100 و UID 1000
RUN if ! getent group 100 >/dev/null; then \
        groupadd --gid 100 ma-group; \
    fi && \
    useradd --uid 1000 --gid 100 --create-home --shell /usr/sbin/nologin ma-user

WORKDIR /home/ma-user

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .
COPY models/ ./models/

RUN chown -R 1000:100 /home/ma-user

USER 1000:100

EXPOSE 8080

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8080"]

FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1
RUN useradd -m -u 1000 -g 100 ma-user
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt
COPY --chown=1000:100 app.py /home/ma-user/app.py
COPY --chown=1000:100 models/ /home/ma-user/models/
USER ma-user
WORKDIR /home/ma-user
EXPOSE 8080
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8080"]

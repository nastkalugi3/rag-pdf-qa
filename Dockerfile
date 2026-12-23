FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 EMBED_PROVIDER=local LLM_PROVIDER=stub
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY ragapp/ ./ragapp/
COPY sample/ ./sample/
COPY eval/corpus/ ./eval/corpus/
COPY .streamlit/config.toml ./.streamlit/config.toml
COPY app.py cli.py ./
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]

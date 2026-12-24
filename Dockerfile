FROM python:3.12-slim
WORKDIR /app
COPY dashboard/requirements.txt /app/dashboard/requirements.txt
RUN python -m pip install --no-cache-dir -r dashboard/requirements.txt \
    && useradd --create-home dashboard
COPY dashboard /app/dashboard
COPY .streamlit /app/.streamlit
COPY data/dashboard /app/data/dashboard
COPY data/processed/lineup_optimizer_benchmark /app/data/processed/lineup_optimizer_benchmark
USER dashboard
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=5)"
CMD ["python", "-m", "streamlit", "run", "dashboard/app.py", "--server.address=0.0.0.0", "--server.port=8501"]

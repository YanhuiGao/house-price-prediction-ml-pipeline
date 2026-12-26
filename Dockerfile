FROM python:3.12.16-slim-trixie

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    HOME=/home/dashboard
WORKDIR /app
COPY requirements.txt ./
# Optional local wheel mirror for disconnected builds.
ARG PIP_FIND_LINKS
ARG PIP_NO_INDEX
RUN python -m pip install --disable-pip-version-check --no-cache-dir --no-compile -r requirements.txt \
    && python -m pip check \
    && mkdir -p /home/dashboard && chown 10001:10001 /home/dashboard

COPY .streamlit/config.toml .streamlit/
COPY app/*.py app/
COPY pages/*.py pages/
COPY data/app/*.csv data/app/
COPY models/listing_forest.joblib models/
USER 10001:10001
RUN python -c "from app.inference import load_model,examples,predict_price; from app.explain import breakdown; m=load_model(); assert len(m.feature_names_in_)==22 and m[-1].n_features_in_==34; r=next(iter(examples(m).values())); breakdown(m,r,predict_price(m,r))"

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD ["python","-c","from urllib.request import urlopen; urlopen('http://127.0.0.1:8501/_stcore/health',timeout=5).read()"]
CMD ["python","-m","streamlit","run","app/dashboard.py","--server.port=8501","--server.address=0.0.0.0"]

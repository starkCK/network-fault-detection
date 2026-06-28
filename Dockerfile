# Network Fault Detection — reproducible image.
# Trains at BUILD time (downloads NAB, writes outputs/) so the container serves
# a working dashboard immediately, with no network access needed at run time.
FROM python:3.12-slim

WORKDIR /app

# libgomp1 = OpenMP runtime needed by scikit-learn / torch (absent from -slim).
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install the CPU-only PyTorch wheel first (smaller, no CUDA). It satisfies the
# `torch` pin in requirements.txt, so the next step won't re-pull a GPU build.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY data_prep.py train.py app.py ./

# Bake the data download + trained scores/metrics into the image.
RUN python train.py

ENV STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
EXPOSE 8501

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]

FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch torchvision && \
    pip install --no-cache-dir -r requirements.txt gdown

COPY . .

RUN mkdir -p /app/models /app/outputs && chmod -R 777 /app/models /app/outputs

ENV PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app:/app/src \
    HOME=/tmp \
    TORCH_HOME=/tmp/torch \
    MPLCONFIGDIR=/tmp/mpl

EXPOSE 7860

CMD ["sh", "-c", "python scripts/fetch_bundle.py && streamlit run app.py --server.port=7860 --server.address=0.0.0.0 --server.headless=true"]

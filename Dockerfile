# MaAI-NodDet: CPU image for the real-time server and the annotation CLI.
#   docker compose up                                   -> server + browser demo on http://localhost:8765
#   docker compose run --rm noddet annotate /data/a.mp4  -> /data/a.nod.eaf, /data/a.nod.csv
FROM python:3.11-slim

# libGL / EGL / GLES / GLib for mediapipe and OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libegl1 libgles2 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
# CPU build of PyTorch (set TORCH_INDEX to a CUDA index, e.g. https://download.pytorch.org/whl/cu124, for a GPU image)
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
# moshi (Mimi) needs torch < 2.10; pin the installed build so the next step cannot swap it for the CUDA wheel on PyPI
RUN pip install --no-cache-dir "torch>=2.2,<2.10" --index-url ${TORCH_INDEX} \
    && pip freeze | grep -i "^torch==" > /tmp/torch-constraint.txt
COPY pyproject.toml LICENSE THIRD_PARTY_NOTICES.md ./
COPY docs/pypi.md ./docs/pypi.md
COPY src ./src
RUN pip install --no-cache-dir -c /tmp/torch-constraint.txt .

# models (optional local model files) and downloads (MediaPipe face model, Mimi) live in volumes
ENV MAAI_NODDET_MODEL_DIR=/models \
    MAAI_NODDET_CACHE=/cache \
    HF_HOME=/cache/hf
VOLUME ["/models", "/cache"]
EXPOSE 8765
ENTRYPOINT ["maai-noddet"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8765"]

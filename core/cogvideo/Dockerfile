# CogVideoX-2b text-to-video (Hugging Face Diffusers, PyTorch). stable-diffusion.cpp has no CogVideoX support, so this is its own service.
# The base image is pinned by digest, the same one as agent/Dockerfile: change both together (the how-to is there).
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
WORKDIR /app
COPY requirements.txt .
# requirements.txt is a lock file (every package pinned, with hashes): pip refuses anything that differs. Change it with README > Updating dependencies.
RUN pip install --no-cache-dir --require-hashes -r requirements.txt
COPY server.py generate.py ./
# The model files come from the Settings panel (sdmodels/): never let the libraries reach out to Hugging Face on their own.
# HOME is /tmp because uid 10001 has no home folder and the CUDA and PyTorch caches default to ~/.nv and ~/.cache.
ENV HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 HOME=/tmp
# Not root: the service reads /app and the read-only /models mount and writes only into /tmp (job files, videos and ffmpeg's scratch folder).
# docker-compose.yml sets no `user:` for this service, so this line is what runs.
USER 10001:10001
CMD ["python", "server.py"]

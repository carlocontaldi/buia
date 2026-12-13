# The base image is pinned by digest (Python 3.12.16 on Debian trixie, built 2026-11-24), so a rebuild starts from the same one. To move to a newer build,
# replace the digest with the "Digest:" line of  docker buildx imagetools inspect python:3.12-slim  (and in cogvideo/Dockerfile too).
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
WORKDIR /app
COPY requirements.txt .
# requirements.txt is a lock file (every package pinned, with hashes): pip refuses anything that differs. Change it with README > Updating dependencies.
RUN pip install --no-cache-dir --require-hashes -r requirements.txt
COPY agent.py auth.py models.py sdmodels.py videogen.py imagegen.py mediain.py VERSION ./
COPY static ./static
# Not root when the image is started on its own. docker-compose.yml always sets `user:` for this service (BUIA_UID/BUIA_GID, 0:0 on Windows),
# which replaces this line, so under Compose nothing changes. The process only reads /app and writes into the folders Compose mounts.
USER 10001:10001
CMD ["uvicorn", "agent:app", "--host", "0.0.0.0", "--port", "8000"]

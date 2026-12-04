#!/usr/bin/env bash
# Installs or updates BUIA on Linux, whichever applies: no core/.env yet means install, otherwise update (git pull, rebuild, restart).
# Run it from anywhere:  ./setup.sh [--sd] [--cogvideo] [--tailscale] [--llama] [--no-pull]
#   --sd          also set up image/video generation (clones stable-diffusion.cpp and builds the sd service; the first build is long)
#   --cogvideo    also build the cogvideo service (CogVideoX-2b text-to-video, PyTorch; the first build downloads several GB)
#   --tailscale   also expose the web UI to your tailnet (phone access)
#   --llama       also move to the newest llama.cpp server image: pulls it and pins its digest as LLAMA_IMAGE in core/.env (docker-compose.yml pins an older one; README > Update)
#   --no-pull     update without git pull (you have local commits, or this is not a git clone)
# An existing .env or BUIA.md is never overwritten. Run it as your normal user, not with sudo: it needs the docker group, not root.
# Windows has setup.cmd (core/setup.ps1): the same one script for the same two jobs.

set -eu
set -o pipefail

SD_TAG=master-920-2f88688                                       # stable-diffusion.cpp release the sd service is built from (keep equal to $SdTag in core/setup.ps1)
LLAMA_DEFAULT=ghcr.io/ggml-org/llama.cpp:server-cuda13         # keep equal to the tag in core/docker-compose.yml and to $LlamaDefault in core/setup.ps1

say() { printf '%s\n' "$*"; }
warn() { printf 'WARNING: %s\n' "$*" >&2; }
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

main() {
  sd=0 cogvideo=0 tailscale=0 llama=0 pull=1
  for arg in "$@"; do
    case $arg in
      --sd) sd=1 ;;
      --cogvideo) cogvideo=1 ;;
      --tailscale) tailscale=1 ;;
      --llama) llama=1 ;;
      --no-pull) pull=0 ;;
      -h|--help) sed -n '2,/^$/p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; return 0 ;;
      *) die "unknown option: $arg (./setup.sh --help lists them)" ;;
    esac
  done

  root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
  cd "$root/core"
  [ -f docker-compose.yml ] || die "core/docker-compose.yml is missing next to this script: run it from a clone of the repository."

  # a NAME=value line of .env, the first one with a value (like docker compose, no quotes); empty when there is none
  env_value() { sed -n "/^$1=[^[:space:]]/{s/^$1=//;p;q;}" .env | tr -d '\r'; }
  # NAME=value in .env: replaces the line, or adds it
  set_env() {
    if grep -q "^$1=" .env; then
      sed -i "s|^$1=.*|$1=$2|" .env
    else
      [ -z "$(tail -c 1 .env)" ] || echo >> .env   # the last line may lack its newline
      printf '%s=%s\n' "$1" "$2" >> .env
    fi
  }

  # 1. Install or update?
  if [ -f .env ]; then mode=update; else mode=install; fi
  say "BUIA $mode ($root)"

  # 2. Update: get the newest version first, so the rest of this run is about it. A zip download has no .git and cannot update.
  if [ "$mode" = update ] && [ "$pull" -eq 1 ]; then
    if git -C "$root" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
      git -C "$root" pull --ff-only || die "git pull failed. Fix that, or run ./setup.sh --no-pull to rebuild what you have."
    else
      say "Not a git clone: nothing to pull."
    fi
  fi

  # 3. Docker must work for this user
  command -v docker >/dev/null 2>&1 || die "Docker is not installed. Install Docker Engine: https://docs.docker.com/engine/install/"
  case $(command -v docker) in
    */snap/bin/*) warn "This Docker comes from a snap, which confines it: GPU access and folders outside your home often fail. Install Docker Engine from docker.com, or the docker.io package, instead." ;;
  esac
  docker compose version >/dev/null 2>&1 || die "The Docker Compose plugin is missing (docker compose version fails). Install docker-compose-plugin, or Docker Engine from docker.com."
  if ! out=$(docker info --format '{{.ServerVersion}}' 2>&1); then
    case $out in
      *"permission denied"*) die "Docker refuses this user. Add yourself to the docker group: sudo usermod -aG docker \$USER, then log out and in (or: newgrp docker)." ;;
      *) die "Docker is not running: sudo systemctl start docker. Docker said: $out" ;;
    esac
  fi
  # Which engine answers matters: Docker Desktop and the snap daemon cannot give containers the GPU, and the engine's memory limits the sd build (step 7)
  info=$(docker info --format '{{.OperatingSystem}}|{{.DockerRootDir}}|{{.MemTotal}}' 2>/dev/null || true)
  engine_os=${info%%|*}; rest=${info#*|}; engine_root=${rest%%|*}; engine_mem=${rest#*|}
  case $engine_os in
    *"Docker Desktop"*) die "docker is talking to Docker Desktop (docker context show: $(docker context show 2>/dev/null)). On Linux its VM cannot use an NVIDIA GPU and has little memory, so BUIA cannot run on it. Switch to the Docker Engine with: docker context use default (README > Prerequisites > Linux says how to install the Engine), then run this again." ;;
  esac

  # 4. Stop early if containers cannot use the GPU: docker compose up would fail on it after a long build
  command -v nvidia-smi >/dev/null 2>&1 || die "nvidia-smi is not here: install the NVIDIA driver first (the llama.cpp image needs an NVIDIA GPU). README > Prerequisites > Linux."
  if ! gpu=$(docker run --rm --gpus all ubuntu nvidia-smi 2>&1); then
    case $gpu in
      *"pull access denied"*|*"no such host"*|*"dial tcp"*|*"TLS handshake"*|*"Temporary failure"*|*"i/o timeout"*|*toomanyrequests*)
        warn "Could not test GPU access: Docker could not pull the ubuntu image (no network?). Going on; if the services then fail to start, README > Troubleshooting lists the GPU causes." ;;
      *)
        case "$engine_os $engine_root" in
          *"Ubuntu Core"*|*/var/snap/*) die "The Docker daemon here is the snap one ($engine_root). Snap confinement hides the host's NVIDIA files from containers, so --gpus cannot work. Stop it (sudo snap stop --disable docker), use the Docker Engine from docker.com (README > Prerequisites > Linux), then run this again." ;;
        esac
        case $gpu in
          *CDI*|*cdi*) fix="Generate the CDI spec: sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml" ;;
          *) fix="Install the NVIDIA Container Toolkit, then: sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker && sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml" ;;
        esac
        die "Docker cannot give containers the NVIDIA GPU (docker run --gpus all ubuntu nvidia-smi fails). Docker said: $(printf '%s' "$gpu" | tail -n 3 | tr '\n' ' ') $fix (README > Prerequisites > Linux), then run this again." ;;
    esac
  fi

  # 5. .env: created once from .env.example, never overwritten
  if [ ! -f .env ]; then
    cp .env.example .env
    say "Created .env"
  fi

  # 5a. The CUDA 13 llama.cpp image (the default, and what --llama pins) needs NVIDIA driver 580 or newer
  llama_image=${LLAMA_IMAGE:-$(env_value LLAMA_IMAGE)}; llama_image=${llama_image:-$LLAMA_DEFAULT}   # the shell wins over .env, as in Compose
  driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | sed -n 1p || true)
  if [ "${driver%%.*}" -lt 580 ] 2>/dev/null; then
    case $llama_image in
      *cuda13*) warn "NVIDIA driver $driver is older than 580, which the CUDA 13 llama.cpp image needs. Put LLAMA_IMAGE=ghcr.io/ggml-org/llama.cpp:server-cuda in core/.env (README > Requirements), then run this again." ;;
    esac
  fi

  # 5b. Web UI password: a random one if .env has none, never overwritten
  random_hex() { head -c 16 /dev/urandom | od -An -tx1 | tr -d ' \n'; }   # 32 hex characters: no $ or # for Compose to trip over
  if ! grep -q '^BUIA_PASSWORD=' .env; then
    pw=$(random_hex)
    echo >> .env
    set_env BUIA_PASSWORD "$pw"
    say "Web UI password: $pw   (saved in .env as BUIA_PASSWORD; change it there)"
  elif ! grep -q '^BUIA_PASSWORD=.' .env; then
    warn "BUIA_PASSWORD in .env is empty, so nobody can log in. Put a password after the = and run this again."
  fi

  # 5b-2. Session-signing salt: random and stable for this installation, added on an update too (the agent signs sessions with a key derived from the password and this salt)
  grep -q '^BUIA_SESSION_SALT=.' .env || set_env BUIA_SESSION_SALT "$(random_hex)"

  # 5c. The agent container runs as you, so the files it writes in your buia folder are yours (docker-compose.yml: user:). As root it stays root.
  if [ "$(id -u)" -ne 0 ]; then
    set_env BUIA_UID "$(id -u)"
    set_env BUIA_GID "$(id -g)"
  else
    sed -i '/^BUIA_UID=/d; /^BUIA_GID=/d' .env
    warn "Running as root: the files BUIA writes will belong to root. Run it as your normal user (in the docker group) instead."
  fi

  # 6. Folders and memory file the containers mount. As in docker-compose.yml, BUIA_PATH defaults to the folder above core and VAULT_PATH to .vault inside it.
  # sdmodels/ is made here, always: if Docker made it, it would belong to root and the agent could not download into it.
  buia=$(env_value BUIA_PATH); [ -n "$buia" ] || buia=$(cd .. && pwd)
  vault=$(env_value VAULT_PATH); [ -n "$vault" ] || vault="$buia/.vault"
  mkdir -p "$buia" "$vault" sdmodels
  if [ ! -f "$buia/BUIA.md" ]; then
    cp ../templates/BUIA.md "$buia/BUIA.md"
    say "Created $buia/BUIA.md from the template"
  fi
  # Files an earlier run as root left behind cannot be written by the agent now
  if [ "$(id -u)" -ne 0 ]; then
    stuck=$(find "$buia/chats" "$buia/generated" "$buia/memory" "$buia/.buia-settings.json" sdmodels -not -writable -print -quit 2>/dev/null || true)
    if [ -n "$stuck" ]; then
      warn "BUIA cannot write to $stuck (and maybe more): it belongs to another user, probably root from an earlier run. Fix: sudo chown -R $(id -u):$(id -g) \"$buia/chats\" \"$buia/generated\" \"$buia/memory\" \"$buia/.buia-settings.json\" \"$PWD/sdmodels\""
    fi
  fi

  # 7. Optional: image/video generation. The sd service is rebuilt whenever sdcpp/ exists, so an update keeps it.
  profiles=()
  if [ "$sd" -eq 1 ] && [ ! -d sdcpp ]; then
    command -v git >/dev/null 2>&1 || die "git is needed to fetch stable-diffusion.cpp."
    if ! git -c advice.detachedHead=false clone --branch "$SD_TAG" --depth 1 --recurse-submodules --shallow-submodules https://github.com/leejet/stable-diffusion.cpp sdcpp; then
      rm -rf sdcpp
      die "git clone of stable-diffusion.cpp failed"
    fi
  fi
  if [ -d sdcpp ]; then
    profiles+=(--profile sd)
    # the sd image is compiled for one GPU architecture (docker-compose.yml: SD_CUDA_ARCHITECTURES, default 120 = RTX 50 series)
    if ! grep -q '^SD_CUDA_ARCHITECTURES=' .env; then
      cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | sed -n 1p | tr -d '. \r' || true)
      if [ -n "$cap" ]; then
        set_env SD_CUDA_ARCHITECTURES "$cap"
        say "Set SD_CUDA_ARCHITECTURES=$cap in .env (your GPU's compute capability)."
      else
        warn "Could not read the GPU's compute capability: the sd image is built for 120 (RTX 50 series). Set SD_CUDA_ARCHITECTURES in .env if yours differs."
      fi
    fi
    # The upstream Dockerfile compiles with -j$(nproc): on a PC with little memory the compiler is killed after many minutes ("cannot allocate memory").
    # Before the first build, allow about one job per 2 GiB of the engine's memory. An image that is already built keeps its Dockerfile, so a cached build stays cached.
    dockerfile=sdcpp/docker/Dockerfile.cuda
    project=${COMPOSE_PROJECT_NAME:-$(env_value COMPOSE_PROJECT_NAME)}   # the sd image is named <project>-sd (docker-compose.yml: name: buia)
    if [ -f "$dockerfile" ] && [ "${engine_mem:-0}" -gt 0 ] 2>/dev/null && ! docker image inspect "${project:-buia}-sd" >/dev/null 2>&1; then
      cpus=$(nproc 2>/dev/null || echo 1)
      jobs=$((engine_mem / 2147483648)); [ "$jobs" -ge 1 ] || jobs=1
      if [ "$jobs" -lt "$cpus" ] && grep -q 'cmake --build ./build --config Release -j' "$dockerfile"; then
        sed -i -E "s|(cmake --build ./build --config Release) -j[^ ]+|\\1 -j$jobs|" "$dockerfile"
        say "Docker has about $((engine_mem / 1073741824)) GiB of memory: the sd build is limited to $jobs parallel jobs (this PC has $cpus CPUs), so it is slow but finishes."
      fi
    fi
    if [ "$sd" -eq 1 ]; then
      say "Download an image and a video model in the web UI (Settings > Image and video models), or put the files named in SD_ARGS / SD_VIDEO_ARGS (.env) into $PWD/sdmodels"
    fi
  fi

  # 7b. Optional: CogVideoX-2b. The flag lives in .env so that the next update keeps rebuilding the service.
  if [ "$cogvideo" -eq 1 ]; then set_env COGVIDEO on; fi
  if [ "$(env_value COGVIDEO)" = on ]; then
    profiles+=(--profile cogvideo)
    if [ "$cogvideo" -eq 1 ]; then
      say "Download CogVideoX 2B in the web UI (Settings > Image and video models), then click Use. See README > CogVideoX before the first video."
    fi
  fi

  # 8. Optional: the newest llama.cpp image. docker-compose.yml pins one (a known working build, which gets older): pull the moving tag and
  #    pin what it points to now as LLAMA_IMAGE in .env, so that the restart below really runs it (a pull alone changes nothing: Compose
  #    starts the pinned digest, and an old build can pick the wrong file for a quant tag, e.g. PQ2_0 for :Q2_0)
  if [ "$llama" -eq 1 ]; then
    latest=${llama_image%@*}
    docker pull "$latest" || die "docker pull $latest failed"
    say "Newest $latest is:"
    newest=$(docker image inspect "$latest" --format '{{index .RepoDigests 0}}') || die "docker image inspect $latest failed"
    say "$newest"
    case $newest in *@sha256:*) ;; *) die "could not read the digest of $latest" ;; esac
    set_env LLAMA_IMAGE "$latest@${newest#*@}"
    say "LLAMA_IMAGE=$latest@${newest#*@} is now in core/.env. Delete that line to use the image pinned in docker-compose.yml again."
    if [ -n "${LLAMA_IMAGE:-}" ]; then
      warn "LLAMA_IMAGE is set in your shell, which wins over core/.env: this run uses the new image, the next one will not unless you unset it."
      export LLAMA_IMAGE="$latest@${newest#*@}"
    fi
  fi

  # 9. Build and start
  docker compose "${profiles[@]}" up -d --build || die "docker compose up failed"

  # 10. Wait until llama-server answers (up to 2 minutes)
  if command -v curl >/dev/null 2>&1; then
    probe() { curl -fsS --max-time 3 http://127.0.0.1:8000/api/health 2>/dev/null; }
  elif command -v wget >/dev/null 2>&1; then
    probe() { wget -qO- -T 3 http://127.0.0.1:8000/api/health 2>/dev/null; }
  else
    probe() { return 1; }
  fi
  say "Waiting for BUIA..."
  ready=0
  deadline=$((SECONDS + 120))
  while [ "$SECONDS" -lt "$deadline" ]; do
    body=$(probe || true)
    case $body in *'"ready":true'*|*'"ready": true'*) ready=1; break ;; esac
    sleep 2
  done
  if [ "$ready" -ne 1 ]; then
    warn "BUIA is not ready after 120 seconds (the model may still be loading, or curl and wget are missing here). Current services and recent logs:"
    docker compose "${profiles[@]}" ps
    docker compose "${profiles[@]}" logs --tail 50 llama agent
  fi

  # 11. Optional: phone access over Tailscale
  if [ "$tailscale" -eq 1 ]; then
    tailscale serve --bg 8000 || die "tailscale serve failed (a non-root user may need: sudo tailscale set --operator=\$USER)"
    tailscale serve status
  fi

  say ""
  if [ "$mode" = update ]; then
    docker compose "${profiles[@]}" ps
    say "Updated. If a release note says new settings were added, compare core/.env with core/.env.example."
  fi
  say "BUIA is at http://127.0.0.1:8000  -  open Settings to download and select a model."
}

# Everything above is one function and the script ends here, so bash has read it all before git pull can replace this file.
main "$@"
exit

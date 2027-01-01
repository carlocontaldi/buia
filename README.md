<h1 align="center">
  <img src="assets/buia-logo.png" alt="" width="120"><br>
  BUIA
</h1>

<p align="center">
  <b>Your sovereign Artisanal Intelligence, out of Big AI's sight.</b><br>
  Chat, images, video and notes on your own NVIDIA GPU. No ads, no metering, no landlord.
</p>

> **bu·ia** · Italian /ˈbuja/ (*BOO-ya*) · *adjective*, feminine of *buio*
>
> Dark; without light.
>
> **BUIA**: *Bottega Unipersonale d'Intelligenza Artigianale*, a one-person workshop of artisanal intelligence.

<p align="center">
  <img src="assets/buia-banner.png" alt="" width="1280">
</p>

Running everything on your own machine means your private files and client work are not sent to an AI company's
servers, and there is no monthly bill.

BUIA is a local standalone personal assistant: llama.cpp (router mode, CUDA) plus a small FastAPI agent and a web UI. It
generates text, images and videos, reads and writes your notes through file tools, searches the web and reads pages,
remembers things in `BUIA.md`, streams replies, keeps chat history as JSON files, and can be reached from your phone
over Tailscale.

[In use](#in-use) · [Is it for you?](#is-it-for-you) · [What leaves your PC](#what-leaves-your-pc) · [Install](#install) ·
[Requirements](#requirements) · [Security](#security)

## Yours, all of it

Big AI builds factories and rents them to you by the month. BUIA is a *bottega*: a workshop you own.

- **Your work stays home.** The models run on your GPU. Chats, notes, uploads and generated media are files on your
  disk.
- **No meter.** MIT-licensed, with no account, API key, subscription or per-token price. You supply the hardware and the
  electricity.
- **No retirement date.** A model you downloaded is a file on your disk, which its publisher cannot take back. BUIA
  itself moves to a newer version when you run the setup script.

## In use

From the Windows test PC (RTX 5050 Laptop, 8 GB VRAM), with Qwen4-35B-A3B and **Think** on: a question in Italian, then a
request to translate the chat. The replies are the model's own and are not fact-checked.

<p align="center">
  <a href="assets/screenshots/chat-italian.png"><img src="assets/screenshots/chat-italian.png" alt="A question in Italian and Qwen4's answer in the web UI" width="49%"></a>
  <a href="assets/screenshots/chat-translation.png"><img src="assets/screenshots/chat-translation.png" alt="The same chat translated into English, with the model's thinking open" width="49%"></a>
</p>

<p align="center">
  <img src="assets/screenshots/phone-chat.png" alt="The web UI on an Android phone" width="320"><br>
  <sub>The same chat on an Android phone.</sub>
</p>

## Is it for you?

The catch first: you need an NVIDIA graphics card, and the more video memory it has, the better BUIA runs. If you play
games or edit video you may already own one, which makes you the easiest fit.

| Your PC | What to expect |
| --- | --- |
| 8 GB of VRAM and 32 GB of RAM (tested: RTX 5050 Laptop, Windows 11) | Chat (up to Qwen4-35B-A3B, a mixture-of-experts model, in a 2-bit quant), images, and video with every installed engine. The presets are sized for this. |
| GTX 1650 (tested: Ubuntu 26.04) | Small chat models (4B was the largest tried), images and Wan video. CogVideoX ran out of memory. |
| More than 8 GB of VRAM | Room for bigger models; not tested. |
| AMD, Intel or Apple graphics, or no GPU | Not supported. |

The default llama.cpp image needs a GTX 16 or RTX 20 series card or newer (CUDA 13); older NVIDIA cards are untested.
Details are under [Requirements](#requirements) and [What was tested](#what-was-tested).

- **Gamers:** BUIA shares the GPU with your games, and a loaded model keeps its video memory. Quit Docker Desktop before
  you play (Linux: `sudo systemctl stop docker.socket docker.service`; this stops your other containers too). BUIA comes
  back when Docker starts again.
- **Video editors:** expect short clips for drafts and ideas, not finished footage. CogVideoX makes 6 s at 720x480 in
  about 200-250 s at 10 steps on the 8 GB laptop, and its picture-to-video model needs 22-25 min. Before paid work, read
  the model's licence (see [Licences](#licences)).
- **Client work and private files:** read the next section, and consider turning web access off.

## What leaves your PC

The models run locally, and BUIA itself sends no telemetry. These things do use the network:

- **Web search and page reading**, on by default: search words go through your own SearXNG to public search engines, and
  pages are fetched from their sites. The model chooses the words, so they can contain text from your notes. Set
  `WEB_ACCESS=off` in `core/.env` if that is not acceptable (see [Web access](#web-access)).
- **Model downloads and checks**: models come from Hugging Face, and llama.cpp can ask it for a repo's current files
  when it loads a chat model (without an answer it uses the copy on disk).
- **Installing and updating** fetch code, packages and container images.
- **Phone access**, only if you set it up: it goes through your [Tailscale](https://tailscale.com) network and needs a
  Tailscale account.

Docker Desktop and Tailscale are other companies' software with their own data settings.

| Service | Started | What it does |
|---|---|---|
| `llama` | always | llama.cpp server in router mode: the chat models, one in VRAM at a time |
| `agent` | always | the FastAPI agent and the web UI on `127.0.0.1:8000` (the only published port) |
| `searxng` | always | the search engine behind `web_search` (no published port) |
| `sd`, `sd-video` | `-Sd` / `--sd` | stable-diffusion.cpp: image generation and video generation (Wan) |
| `cogvideo` | `-CogVideo` / `--cogvideo` | CogVideoX 2B and 5B I2V video generation (Diffusers, PyTorch) |

## Requirements

- An NVIDIA GPU, and either
  - **Windows 11** with Docker Desktop (WSL2 backend) and its NVIDIA GPU support, or
  - **Linux** with [Docker Engine](https://docs.docker.com/engine/install/) and its Compose plugin (`docker compose`),
    the NVIDIA driver and the [NVIDIA Container
    Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html). Your user
    must be in the `docker` group (`sudo usermod -aG docker $USER`, then log in again). On Ubuntu use Docker Engine from
    docker.com's apt repository, or Ubuntu's `docker.io` together with `docker-compose-v2`; not the snap package and not
    Docker Desktop for Linux, neither of which gives containers the GPU. SELinux hosts (Fedora, RHEL), rootless Docker
    and Podman are untested.
- NVIDIA driver recent enough for CUDA 13: 580 or newer on Linux (the compose file uses `server-cuda13`, pinned by
  digest to build b13709; for an older driver put `LLAMA_IMAGE=ghcr.io/ggml-org/llama.cpp:server-cuda` in
  `core/.env`)
- Git. Tailscale if you want phone access.
- For image and video generation (`-Sd` / `--sd`): the sd image is built for one GPU architecture, 12.0 by default (RTX
  50 series, CUDA 12.8). `setup.cmd -Sd` (Linux: `./setup.sh --sd`) writes yours (from `nvidia-smi`) to `core/.env` as
  `SD_CUDA_ARCHITECTURES`. If it cannot read it, set it there yourself (`nvidia-smi --query-gpu=compute_cap
  --format=csv,noheader` prints it; drop the dot, 8.9 is `89`) and run the setup script again. The chat models and the
  CogVideoX service are not tied to that value.
- Developed and measured on one machine: RTX 5050 Laptop GPU (8 GB VRAM), 32 GB RAM. The image and video presets assume
  that size. What was tested on it and on a second PC is listed next.

### What was tested

Two PCs, always with thinking mode on:

| | Windows 11 (RTX 5050, 8 GB VRAM, 32 GB RAM) | Ubuntu 26.04 (GTX 1650) |
| --- | --- | --- |
| Chat | Qwen3-4B (Q5_K_M), Bonsai-27B (Q1_0), Qwen4-35B-A3B (UD-IQ2_XS) | Qwen2.5-1.5B-Instruct (Q4_0), Qwen2.5-Coder-1.5B-Instruct (Q4_0), gemma-3-4b-it (Q4_K_M), Ternary-Bonsai-2-2B (Q2_0) |
| Images | work | work |
| Video, from the chat | every installed engine | Wan 2.2 only |
| Video dashboard | every installed engine | Wan 2.1 and Wan 2.2; CogVideoX fails (see below) |
| Image dashboard | works | works |
| Pictures and videos as input | work (Bonsai-27B reads both; Qwen4-35B-A3B read a picture) | not tested |
| Web UI on a phone | chat works (Android) | not tested |

CogVideoX gave the better videos on Windows. On the Ubuntu PC its jobs end with "killed: probably out of memory" (exit
code -9, the process was killed), in the dashboard and in the chat, and Wan 2.1 worked from the dashboard only, not from
the chat (the cause of that is not known). Other hardware, models and engines are untested.

## Prerequisites

Install these once, before the first `setup.cmd` / `./setup.sh`. The setup script checks Docker and GPU access and stops
with the fix if something is missing; the steps below are what it points to.

### Windows 11

1. **NVIDIA driver**: a current Game Ready or Studio driver from [nvidia.com](https://www.nvidia.com/drivers) (or the
   NVIDIA app). `nvidia-smi` in PowerShell must print your GPU. You do not install CUDA yourself: it is inside the
   containers.
2. **WSL2**: in an administrator PowerShell run `wsl --install`, then restart.
3. **Docker Desktop** from [docker.com](https://www.docker.com/products/docker-desktop/), with the WSL 2 backend (the
   default). It includes `docker compose`, and containers get the GPU through the NVIDIA driver, with nothing more to
   install. Start it and check: `docker run --rm --gpus all ubuntu nvidia-smi` prints your GPU.
4. **Git**: `winget install Git.Git`, then open a new PowerShell.
5. Optional, for phone access: [Tailscale](https://tailscale.com/download).
6. Optional, for image and video generation: WSL2 gets half of your RAM by default, which can be too little to build the
   sd image or run a video job. Put `[wsl2]` and `memory=16GB` (what you can spare) in `%UserProfile%\.wslconfig`, then
   run `wsl --shutdown` and start Docker Desktop again.

### Linux

The commands are for Ubuntu and Debian; other distributions have equivalents in the linked guides.

1. **NVIDIA driver**: `sudo ubuntu-drivers install` (or the driver from [nvidia.com](https://www.nvidia.com/drivers)),
   then restart. `nvidia-smi` must print your GPU. The default llama.cpp image needs driver 580 or newer (see
   Requirements for older ones).
2. **Docker Engine and the Compose plugin** from
   [docs.docker.com/engine/install](https://docs.docker.com/engine/install/). Use the Engine, not the other two Docker
   packages you may already have:
   - **Docker Desktop for Linux** runs containers in a small VM that cannot use an NVIDIA GPU. If it is installed,
     `docker context ls` shows `desktop-linux *`: switch with `docker context use default` (Desktop sets its own context
     again whenever it starts, so quit it before you run BUIA, or uninstall it).
   - **The snap `docker`** confines the daemon, which hides the host's NVIDIA files from containers. If `docker info`
     says `Operating System: Ubuntu Core` or a root dir under `/var/snap`, stop it with `sudo snap stop --disable
     docker` (or remove it with `sudo snap remove docker` once you know you need nothing in its images and volumes),
     then `sudo systemctl restart docker.socket docker.service`.
3. **The docker group**: `sudo usermod -aG docker $USER`, then log out and in. Run BUIA's scripts as this user, never
   with `sudo`.
4. **NVIDIA Container Toolkit**: install it from the [install
   guide](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html), then:

   ```bash
   sudo nvidia-ctk runtime configure --runtime=docker
   sudo systemctl restart docker
   sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml
   ```

   The last command matters on Docker 29 and newer, which resolves `--gpus` through CDI and fails with `failed to
   discover GPU vendor from CDI` without that file. Run it again after an NVIDIA driver update if the GPU test below
   starts failing.
5. **Check**: `docker run --rm --gpus all ubuntu nvidia-smi` must print your GPU. `./setup.sh` runs this same test first
   and stops, with Docker's own message and the fix, when it fails.
6. **Git**: `sudo apt install git`. Optional, for phone access: [Tailscale](https://tailscale.com/download), then `sudo
   tailscale set --operator=$USER` so that `./setup.sh --tailscale` does not need `sudo`.
7. **Memory for image and video generation**: building the sd image compiles a lot of CUDA code. `./setup.sh --sd` looks
   at the memory Docker has and limits the build to about one parallel job per 2 GiB (slow on 8 GB, but it finishes). If
   the build is still killed (`cannot allocate memory`, `Killed signal terminated program cc1plus`), add swap and run
   the script again:

   ```bash
   sudo fallocate -l 16G /swapfile && sudo chmod 600 /swapfile && sudo mkswap /swapfile && sudo swapon /swapfile
   ```

   The swap file is gone after a restart unless you add it to `/etc/fstab`.

## Install

Windows (PowerShell):

```powershell
git clone https://github.com/carlocontaldi/buia.git $HOME\buia
cd $HOME\buia
.\setup.cmd                # add -Tailscale to expose it to your tailnet, -Sd for image/video generation, -CogVideo for the CogVideoX video model
```

Linux:

```bash
git clone https://github.com/carlocontaldi/buia.git ~/buia
cd ~/buia
./setup.sh                 # add --tailscale to expose it to your tailnet, --sd for image/video generation, --cogvideo for the CogVideoX video model
```

The buia folder is the repository and the folder the agent reads and writes (`BUIA_PATH`). `setup.cmd` runs
`core/setup.ps1`, `setup.sh` is the same on Linux. One script installs and updates: with no `core/.env` yet it installs,
otherwise it updates (see Update). Installing checks Docker and GPU access, creates `core/.env` from `.env.example`
(with a random web UI password and session salt) and `BUIA.md` from `templates/BUIA.md`, builds and starts the core, and
waits until it answers. It never overwrites an existing `.env` or `BUIA.md`. `BUIA_PATH` and `VAULT_PATH` in `.env` are
optional: the buia folder defaults to the folder above `core`, the vault to `.vault/` inside it. On Linux, run
`setup.sh` as your normal user, not with `sudo`: it puts your user and group ids in `.env` (`BUIA_UID`, `BUIA_GID`), so
the agent container runs as you and the files it writes in your buia folder (`chats/`, `generated/`, `memory/`) are
yours, not root's.

The agent's file tools refuse these places in the buia folder:

- `core/`: it holds `.env` and the scripts and is recognised by `setup.ps1` and `docker-compose.yml`, so keep `.env`
  there, not next to `BUIA.md`;
- `.git`, `templates/` and `README.md` at the top: they belong to the repo;
- `.obsidian/`: plugins there are code Obsidian runs;
- `.vault/`: read it as `vault/`, which is mounted read-only; set `VAULT_PATH` to another folder, such as an Obsidian
  vault, to read that instead.

The agent's notes live in `memory/`.

Run this README's `docker compose`, test and lock-file commands in `core/`, where `docker-compose.yml` and `.env` are.

Then open http://127.0.0.1:8000 and log in with the password the setup script printed (`BUIA_PASSWORD` in `.env`; edit
it there and run `docker compose up -d` to change it). Click **Settings**, check a Hugging Face repo, download a quant
marked `fits`, click **Use**.

## Web UI

- **Settings** shows this machine's GPU, RAM and disk, has the theme selector, downloads and selects chat models
  (Hugging Face repo, quant marked `fits` or not), then the image and video presets below them.
- **Image dashboard** (header button, "Image" on a phone, "Img" on a small one) makes images from a form with a
  progress bar, see [Image dashboard](#image-dashboard).
- **Video dashboard** (header button, "Video" on a phone, "Vid" on a small one) makes videos from a form with a progress bar, see [Video
  dashboard](#video-dashboard).
- **Attach** (the paperclip beside the message box, or paste a picture) puts pictures and videos on a message, see
  [Pictures and videos as input](#pictures-and-videos-as-input).
- **Ask to see what you already have** ("show me a random picture", "the latest cat video"): the model searches the names
  and folders of PNG, JPEG, WebP, GIF, WebM, MP4 and MOV files in `buia/` and `vault/` and shows up to 4 in the chat. It is
  given the names, not the pictures. BUIA's own art in `assets/` and `site/` is left out unless you name the folder. A
  generated file shown this way counts as used by that chat. To build on a file that is outside `generated/` and
  `inputs/`, attach it first. A MOV plays only if your browser can play its codec.
- **Think** lets the model reason before it answers (slower, uses more context). Off by default.
- **Theme** (in Settings, beside This machine): Plain (default, follows your operating system's light or dark setting),
  Light, Dark, Sepia, BUIA. Think and Theme are kept per browser.
- **Chats** lists the chats saved as JSON files in `chats/` inside your buia folder (paged; an unreadable one can be
  downloaded for recovery). **Generated media** opens the saved image/video gallery. Files referenced by chats cannot be
  deleted until those chats are removed.

## Update

```powershell
cd $HOME\buia
.\setup.cmd                # finds core\.env, so: git pull + rebuild + restart
.\setup.cmd -Llama         # same, and move to the newest llama.cpp server image (its digest becomes LLAMA_IMAGE in core\.env)
.\setup.cmd -NoPull        # rebuild without pulling (local commits, or a copy that is not a git clone)
```

On Linux it is `./setup.sh`, with `--llama` and `--no-pull`. An update pulls (`git pull --ff-only`), rebuilds what is
installed (`sd` if `core/sdcpp/` exists, `cogvideo` if `COGVIDEO=on`), restarts, and adds to `.env` what a newer version
needs and it lacks (a web UI password, the session salt). It never changes a value that is there, except `LLAMA_IMAGE`
when you ask for `--llama`.

`--llama` (`-Llama`) pulls the moving `server-cuda13` tag, writes the digest it points to as `LLAMA_IMAGE` in `core/.env`
and restarts `llama` with it; a pull alone would change nothing, because Compose starts the digest pinned in
`docker-compose.yml`. Delete that line from `core/.env` to go back to the pinned build.

The release number is in `core/agent/VERSION` and in the answer of `http://127.0.0.1:8000/api/health`; give it when you
report a problem.

## Phone (Tailscale)

`.\setup.cmd -Tailscale` (Linux: `./setup.sh --tailscale`), or by hand `tailscale serve --bg 8000`; open the
`https://...ts.net` address from `tailscale serve status` on a phone signed in to the same tailnet. Use `serve`, never
`funnel`: the agent has one shared password only and can write notes. Everyone on your tailnet can reach the login page,
so limit that to your own devices in the Tailscale access rules.

## What lives where

| In git | Not in git (git-ignored or kept elsewhere, never committed) |
| --- | --- |
| `core/` (`agent/` code and web UI, `docker-compose.yml`, scripts), `templates/`, `tools/`, `assets/`, `.github/workflows/`, `setup.cmd`, `setup.sh` | `core/.env` (token, password, optional paths), `BUIA.md`, `chats/`, `generated/`, `inputs/`, `.buia-settings.json`, your notes (`memory/`), `.vault/`, `.obsidian/`, downloaded chat models (Docker volume `models`), `sdcpp/` and `sdmodels/` |

## Settings

All settings are in `.env` (each is documented in `.env.example`). Common ones: `CTX_SIZE`, `KV_CACHE_TYPE`,
`MEMORY_FILES` (`.md` files loaded on every request; default `buia/BUIA.md`, `buia/memory/*.md`,
`buia/memory/projects/*.md`, paths as the agent sees them: `buia/` is your buia folder), `GPU_VRAM_MB` (only if Settings
cannot read the GPU), `ALLOWED_HOSTS` (extra host names for the web UI, see Security), `BUIA_PASSWORD` (the web UI
password), `WEB_ACCESS` (`on` by default, see Web access), `NO_VISION` (`1`: chat models do not read pictures, see
[Pictures and videos as input](#pictures-and-videos-as-input)).

## Troubleshooting

- `docker compose config` prints the resolved configuration and catches path or syntax mistakes.
- `docker compose logs llama --tail 50` and `docker compose logs agent --tail 50` show what each container is doing.
- Settings says the GPU is not detected: set `GPU_VRAM_MB` in `.env`, then `docker compose up -d`.
- Linux, no GPU in the containers: `docker run --rm --gpus all ubuntu nvidia-smi` must print your GPU, and `./setup.sh`
  stops when it does not. By message:
  - `could not select device driver` or `unknown or invalid runtime`: the NVIDIA Container Toolkit is missing or not
    configured (Prerequisites > Linux, step 4).
  - `failed to discover GPU vendor from CDI`: `sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml`.
  - `failed to fulfil mount request: open /usr/bin/nvidia-...: no such file`, or `docker info` shows `Ubuntu Core` or
    `/var/snap`: the daemon is the snap one (Prerequisites > Linux, step 2).
  - `docker info` shows `Docker Desktop`, or `docker context ls` marks `desktop-linux` with `*`: `docker context use
    default`.
- Linux, `./setup.sh --sd` fails after many minutes with `cannot allocate memory` or `Killed signal terminated program
  cc1plus`: the build ran out of memory. The script already limits the jobs by the memory Docker has; add swap
  (Prerequisites > Linux, step 7) or lower `-j` in `core/sdcpp/docker/Dockerfile.cuda` by hand, then run it again.
  Windows: raise `memory=` in `.wslconfig`.
- A model download appears in Settings and is gone a moment later, without an error: llama.cpp refused it. `docker
  compose logs llama --since 10m` says why. Check the quant you picked: the list shows only language-model quants
  (vision projectors named `mmproj` and drafter files are left out), and a model in a new format may need a newer
  llama.cpp image (Update, `--llama`).
- A quant downloads as another file and then fails with `invalid ggml type 142` (`Ternary-Bonsai-2-2B-gguf:Q2_0`
  arrives as `...-PQ2_0.gguf`, which only PrismML's fork can read): the llama.cpp image is older than 2026-11-04 and
  matches the tag inside the longer name `PQ2_0`. Run `./setup.sh --llama` (Windows: `.\setup.cmd -Llama`), check with
  `docker compose ps` that `llama` was recreated, delete the wrong model in Settings (it stays listed, as `:PQ2_0`) and
  download the quant again.
- Linux, the agent cannot save chats, notes or models (`Permission denied`): those folders belong to root, because
  Docker ran as root before `BUIA_UID` was in `.env`. `./setup.sh` prints the `sudo chown -R` command for the folders it
  finds.

## Qwen4

In **Settings**, check `unsloth/Qwen4-35B-A3B-GGUF`. It needs llama.cpp b12969 or newer. The default image is new
enough, but a `LLAMA_IMAGE` line in `core/.env` overrides it: delete that line, or refresh it with `-Llama` / `--llama`.

- The download is 11 to 22 GB larger than what the model takes in memory: its last file is a lookup table that
  llama.cpp reads from the SSD as it goes.
- With an 8 GB GPU and about 16 GB of RAM for Docker, `UD-IQ2_XS` (24.5 GB to download, about 13 GB in memory) is a
  place to start. With `memory=24GB` in `.wslconfig` the 3-bit and 4-bit quants pass the fit check too.
- Tried on the 8 GB test PC with `UD-IQ2_XS` and Think on: chat in Italian and English, reading an attached picture and
  calling the video tool. Speed and memory use are not recorded.
- Experts that do not fit in VRAM stay in RAM, with the busiest cached on the GPU (`MOE_CACHE_FIT` in `core/.env`).
- Tick **Think** for code and multi-step tasks. Do not add `--reasoning-effort` to `LLAMA_EXTRA_ARGS`: Qwen4 then
  refuses every message sent with Think off.

## Web access

From the first start the assistant can search the web and read pages: `web_search` asks a bundled
[SearXNG](https://docs.searxng.org/) (compose service `searxng`; no account, API key or published port) and `web_fetch`
reads one page as plain text with its links. The first start downloads the SearXNG image. `WEB_ACCESS=off` in `.env`
plus `docker compose up -d` turns the tools off; the `searxng` container then idles unless you also run `docker compose
stop searxng`. If a search says it is not available, `docker compose logs searxng --tail 50` shows why. Searches go from
your PC through SearXNG to Brave, DuckDuckGo, Google and other engines, so they are as visible to those as any search
you type yourself. The `searxng` image is the moving `latest` tag, unlike the llama image; to freeze it, follow the
comment above the service in `docker-compose.yml`.

## Image and video generation (optional)

`.\setup.cmd -Sd` (Linux: `./setup.sh --sd`) clones stable-diffusion.cpp (pinned release, with submodules) into
`sdcpp/`, creates `sdmodels/` (both in `core/`) and builds the `sd` service; the first build compiles for CUDA and takes
a while.

1. Open **Settings** > **Image and video models**, **Download** a preset (Z-Image Turbo for images; Wan 2.1 T2V 1.3B or
   Wan 2.2 TI2V 5B for video), then **Use**. Downloads come from Hugging Face into `sdmodels/`, resume after a cancel or
   a dropped connection and are checked against their sha256. A few seconds after **Use** the sd server restarts with
   that model (`sd-run.sh` watches `sdmodels/active-image.args` and `active-video.args`).
   - **Fit verdict.** Each model shows a verdict like the chat models (fits, tight, needs RAM offload, may not fit),
     with the reason as a tooltip in the check box. Streamed sd presets use the resident compute-buffer estimate (or
     `--max-vram` when set), not the file size; CogVideoX uses the transformer + VAE size; a single-file checkpoint adds
     its exact weights, counted from the safetensors header. The compute-buffer part is an estimate per family, not
     derived from the header. Unknown sizes show no badge. Here and for chat models, the RAM a loaded chat model holds
     counts as free, because that model is unloaded first. Measured so far: Wan 2.1 at 512x512 with 33 frames on 8 GB;
     CogVideoX 2B for speed only (below), its peak VRAM not yet recorded; not yet Wan 2.2 TI2V 5B, FLUX.1 schnell, SDXL
     and SD 1.x.
   - **Custom models.** Check any Hugging Face repo of a supported family and add a file: Z-Image Turbo, Wan 2.1 T2V
     1.3B, Wan 2.2 TI2V 5B and FLUX.1 schnell (GGUF, found by file name, reusing the preset's companion files and
     flags), and single-file SD 1.x or SDXL checkpoints (`.safetensors`, found by their tensor names whatever the file
     is called; distilled ones such as Turbo or Lightning get a warning because the flags are for standard models).
     CogVideoX has no customs: its service reads one fixed folder. Paths containing whitespace or shell wildcards
     (`*?[]`) are refused because the sd runner passes model flags as shell words. Customs are saved in
     `sdmodels/custom.json` and use the same Download / Use / Delete buttons.
   - **By hand.** Put the files into `sdmodels/`, set `SD_ARGS` / `SD_VIDEO_ARGS` in `.env` as in `.env.example`, then
     `docker compose --profile sd up -d`. They apply while no model has been chosen with Use.
2. The sd server runs one model at a time (an image model cannot make videos and the other way round), hence two
   servers.
3. Ask the assistant for an image or a video. Before each job the chat model is unloaded to free VRAM; it loads again on
   your next message. Results are saved in `generated/` inside your buia folder and shown inline in the chat.

`tools/sd_smoke.py` runs one small video job against the sd server to check it end to end and saves it in `generated/`
(instructions at the top of the file). The setup script (`.\setup.cmd`, or `./setup.sh` on Linux) rebuilds the sd
service too once `sdcpp/` exists.

A generation keeps running if you close the page, the phone sleeps or you press Stop. The result is added to the chat
when it is done (reopen the chat to see it), and the chat accepts the next message after that. Each service keeps its
newest 60 MB of Docker logs (3 files of 20 MB); `docker compose logs sd | findstr /c:"compute buffer"` (Linux: `docker
compose logs sd | grep "compute buffer"`) shows the buffer sizes of the last job.

### Video dashboard

The **Video dashboard** button in the header makes a video without the chat. Pick a downloaded video model (one not in
use shows a **Use** button; the video server restarts and the form waits for it), write the prompt and press
**Generate**.

- The form follows the picked model. **Wan 2.1 / 2.2** (and any model `sd-video` runs): negative prompt, width, height,
  frames, frames per second, steps, cfg scale, sampler, flow shift, seed; cfg scale, sampler and flow shift are
  optional, left empty they keep the flags the model was started with (shown as the grey hint). **CogVideoX**: negative
  prompt, steps (10-50), guidance scale (1-20, default 6) and seed; its 720x480x49 format is fixed. Size, frames and
  steps stop at the limits `generate_video` uses (`VIDEO_MAX_*` in `core/agent/agent.py`). Seed -1 picks a random one;
  the one used is shown next to the video. Values are remembered per model in your browser; **Reset parameters**
  restores the defaults.
- The progress bar goes through the phases (waiting, loading, sampling, decoding) with the exact step beside it, e.g.
  `Sampling 7/10 · 41 s`; it is one scale for all phases, so its sections are a layout, not shares of the time.
  CogVideoX reports its steps in the job. stable-diffusion.cpp's job answer has no progress, only its output has, so
  `sd-run.sh` also copies that to the `sdlogs` volume (`active-video.log`, emptied at every server start and past 10 MB)
  and the agent reads it from there (read-only). Without the volume the bar is not filled and shows what is happening
  and the elapsed time.
- One video at a time: the chat refuses new messages while it runs (its model would load next to the video model), and
  the chat model is unloaded before the job as for `generate_video`. Reloading the page shows the running job again. The
  video is saved in `generated/`, not added to a chat.
- **Cancel** under the bar ends the job and frees the chat. CogVideoX stops at once. stable-diffusion.cpp's server
  cannot interrupt a generating job, so the video server is restarted instead (`sd-run.sh`, a few seconds; the model
  loads again on the next job). A video that finishes at the same moment is kept.

### Image dashboard

The **Image dashboard** button in the header makes an image without the chat, like the Video dashboard (same one-job-at-a-time
rule, **Use** for a model that is not running, **Cancel**, the grey hints, values remembered per model in your browser). The
form: negative prompt, width, height (multiples of 16, 256 to `IMAGE_MAX_SIDE`), steps (up to `IMAGE_MAX_STEPS`), cfg scale,
sampler and seed. Steps, cfg scale and sampler are optional: left empty they keep the flags the model was started with, which
matters for distilled models such as Z-Image Turbo and FLUX.1 schnell. Progress is read from the image server's log
(`active-image.log` on the `sdlogs` volume). The image is saved in `generated/`, not added to a chat. Text to image only.

### CogVideoX 2B (optional second video engine)

stable-diffusion.cpp cannot run CogVideoX, so `.\setup.cmd -CogVideo` (Linux: `./setup.sh --cogvideo`) builds a separate
`cogvideo` service (`core/cogvideo/`: Hugging Face Diffusers on PyTorch with CUDA; the image is several GB, the first
build takes a while). It sets `COGVIDEO=on` in `.env`, so the setup script rebuilds it too, and does not need `-Sd`.
Then, in **Settings**:

1. **Download** *CogVideoX 2B* (about 13.8 GB from `zai-org/CogVideoX-2b` into `sdmodels/CogVideoX-2b/`, checked against
   sha256 like the other presets), then **Use**. From then on `generate_video` sends its jobs to the cogvideo service;
   **Use** on a Wan preset (or deleting CogVideoX) sends them back to `sd-video`, which is left alone in between. Only
   one video model is in use at a time; image generation is not affected.
2. One format: **720x480, 49 frames at 8 fps (6 s)**, English prompts of at most 226 tokens. The assistant's `width`,
   `height` and `frames` arguments are ignored; `steps` go from 10 to 50 (default 50, the model card's value).
3. Each video runs in a fresh process, so the service holds no VRAM or RAM while idle. The 9.5 GB T5 text encoder runs
   on the CPU first and is freed, then the 3.4 GB transformer and the VAE take turns on the GPU. That needs about 12 GB
   of free RAM: on Windows inside Docker Desktop's WSL2 VM, which by default gets half of your RAM (shared with the
   other containers); on Linux the host's. If a job ends with "killed: probably out of memory", on Windows raise
   `memory=` in `%UserProfile%\.wslconfig` (`[wsl2]` section) and run `wsl --shutdown`; on Linux close other programs.
   It ran on the Windows PC (32 GB) but was killed every time on the Ubuntu test PC (GTX 1650), so it is not known to
   work on Linux yet; Wan 2.2 and Wan 2.1 are the video engines tested there.
4. **Measured on the 8 GB laptop:** about 200-250 s per video at 10 steps (720x480, 49 frames); at the default 50 steps
   expect up to about five times that, 17-21 min (an estimate: the text encoder and the decode do not scale with steps);
   peak VRAM and RAM not yet recorded (timeout 1 hour). To check it, run `docker compose cp ../tools/sd_smoke.py
   agent:/tmp/sd_smoke.py` and `docker compose exec -T -e SD_URL=http://cogvideo:1234 agent python /tmp/sd_smoke.py 720
   480 49 10` while `docker compose logs -f cogvideo` shows `step i/N`. If it is too slow, give the assistant fewer
   steps or lower the default (`COG_DEFAULT_STEPS` in `core/agent/agent.py`).

### CogVideoX 5B I2V (picture to video)

The same `cogvideo` service also runs **CogVideoX 5B I2V**, so *Start from* and **Continue this video** work with CogVideoX
too. In **Settings** download *CogVideoX 5B I2V* (about 21.6 GB from `zai-org/CogVideoX-5b-I2V` into
`sdmodels/CogVideoX-5b-I2V/`, a folder of its own) and **Use** it. It is one video model in use at a time, as for the 2B:

- Every video starts from a picture (a video is continued from its last frame and joined after it, as with Wan). The
  service takes the 5B model when the job carries a picture and the 2B model when it does not, but BUIA only sends what the
  model in use accepts: with the I2V model a request without a source is refused, with the 2B model a request with one is.
  To have both, download both and switch with **Use**.
- Same format as the 2B: 720x480, 49 frames at 8 fps, English prompts of at most 226 tokens; the picture is scaled to fill
  720x480 and the overflow is cut off.
- The 11.3 GB transformer (bf16) is bigger than an 8 GB GPU, so it is moved to the GPU layer by layer
  (`enable_sequential_cpu_offload`). That runs on any GPU but is slow. The fit check in Settings shows it as running
  with offload.
- **Measured on the 8 GB laptop** (Windows, 11.6 GiB of RAM for Docker): a video at 10 steps took 22 to 25 min, one
  that continued it and was joined to it 23 min; GPU memory in use peaked at 7.5 GB. Each step took about 2 min, so at
  the default of 50 steps expect about 1 h 45 min (an estimate; the timeout for this model is 3 hours), and the chat
  waits that long. Peak RAM and the quality of continued videos are not measured. The same out-of-memory risk as for
  the 2B on the Ubuntu PC applies, more so.

## Pictures and videos as input

Pictures (PNG, JPEG, WebP, GIF) and videos (WebM, MP4, MOV) can go into three places. They are stored in `inputs/` inside your
buia folder (a plain folder: delete files there when you no longer need them; a chat that used one then shows a broken
picture). Up to 4 files on a message, a picture at most 25 MB, a video 100 MB and 10 minutes.
Every file is checked by its first bytes, not its name, and read by one ffmpeg (the `imageio-ffmpeg` package in the agent image),
which is told what the file is and may open files only.

- **Chat.** A model that has a vision projector (an `mmproj` file in its Hugging Face repo, downloaded with it) looks at the
  attached pictures; a video reaches it as up to 4 frames spread over it, scaled to 768 pixels (fewer when a message has many
  files, 8 pictures at most). Only the newest message that has files shows its pictures to the model: older ones stay as a
  line with the file's name, so the history does not grow by pictures and llama.cpp can reuse its cache of the prompt.
  Settings marks a quant that reads pictures and counts the projector in its fit check (the estimate assumes the 16-bit
  projector). A model without a projector, or with `NO_VISION=1` in `.env`, is told the file names and that it cannot see
  them: it still knows the names, so it can pass them on. A picture can contain text that tries to give the model orders, so
  a message that showed pictures to the model is treated like one that read a web page: it cannot change the memory files.
  A model downloaded while `NO_VISION=1` was set, or before the vision change, has no projector: download it again.
- **Image dashboard.** *Base* (optional) is an uploaded or generated picture, or a frame of a video (*Frame of a video*: last or
  first), changed instead of starting from noise; *Strength* says how far the result may move from it (1 ignores it, 0.75 is
  the default). The picture is scaled to fill the width and height of the form and the overflow is cut off.
- **Video dashboard.** *Start from* is a picture, where the video begins, or a video, which is continued from its last frame; the
  new part is joined after the old one (one new `generated/` file with the old video's size and frame rate; *Join to the
  original*: no keeps the new part alone). Under a finished image or video, **Change this image**, **Make a video from it** and
  **Continue this video** fill that field. Only a video model that takes a picture can do this: **Wan 2.2 TI2V 5B** and **CogVideoX 5B
  I2V** can. **Wan 2.1 T2V** and **CogVideoX 2B** make video from text only, and the form says so instead of ignoring the
  picture (a server started with flags BUIA does not know is tried). CogVideoX 5B I2V is the other way round: it cannot make
  a video without a picture and refuses a request that has none.
- **Chat tools.** `generate_image` and `generate_video` take `source` (the file name, which the model reads from the
  attachment line or from an earlier result), `strength`, `frame` and `join`, so "continue this video" or "make a picture
  like this one" work from the chat too.

Not done: video as a model's own input kind (a video is always frames, which works with every vision model), video to video
(restyling a clip) and mask editing. Tested on the Windows PC only (see [What was tested](#what-was-tested)); with
Bonsai-27B, llama-server loaded the Q8_0 projector.

## Security

The web UI is protected by one password (`BUIA_PASSWORD` in `.env`): every API call except the login and the health
check needs the session cookie a login sets (HttpOnly, `SameSite=Strict`, valid 30 days, signed with a key derived from
the password and a random per-installation salt, `BUIA_SESSION_SALT` in `.env`, so changing either logs everyone out).
Five wrong passwords in a row lock the login for a minute. Without a password nobody can log in. It is meant for
`localhost` and your own tailnet, not the open internet. Notes, search results and web pages can contain text that tries
to give the model orders (prompt injection). The prompt tells the model to treat file text as data, but that is only a
request, so the limits that matter are in the code:

- The web UI answers only to the host names `localhost`, `127.0.0.1` and `*.ts.net` (plus `ALLOWED_HOSTS` in `.env`), so
  a web page you visit cannot reach the agent on your PC through DNS rebinding.
- Names that Windows reads as another file are refused: 8.3 short names (`OBSIDI~1`), a trailing dot or space, `:` (NTFS
  streams) and device names such as `NUL` or `COM1`. Without that, `memory.` or `OBSIDI~1` could get past the checks on
  `.obsidian` and the memory files, which compare spellings.
- The file tools write `.md` and `.txt` files only: no scripts, no `.json` (chats, settings), no media. `overwrite` must
  be a real `true`.
- Memory files (`MEMORY_FILES`) are loaded into every later prompt, so whatever lands in them acts like a standing
  instruction. After the model has read any other file in a message, or used a web tool (web pages and search results
  are unvetted text like notes), it cannot change them in that message; the user asks again in a new one.
- `web_fetch` opens only an address you wrote in the chat or one that a search or a page listed in that same reply, so a
  page cannot make the model open an address it built (for example one with your notes in the query), because such an
  address was never listed. It opens public internet addresses only: `localhost`, your home network, the other
  containers (the model server, the search server), cloud metadata addresses and your tailnet are refused. This is
  checked again at every redirect and the connection goes to the address that was checked, so a second DNS answer cannot
  redirect it. It reads at most 1.5 MB of HTML, text, JSON or XML per page, and 8000 characters per tool call.
- `/api/files/` hands the browser pictures and videos from `buia/` and `vault/`, by extension, after the login. It
  refuses what the file tools refuse (a clone of this repo, `.obsidian/`, paths outside the two folders) and hidden files.
- Uploads (`/api/inputs`) need the login like everything else. A file is kept only when its first bytes say PNG, JPEG, WebP,
  GIF, WebM, MP4 or MOV and ffmpeg can read a picture from it; it is stored under a name BUIA makes (the name the browser sent
  only flavours it), and ffmpeg is told the file's kind, may open files only (no network, no playlists) and runs in a private
  temp folder, with nothing from the request on its command line but numbers.
- No new message in a chat while its generation is running. There is no limit on how many images or videos one message
  can ask for; only `MAX_STEPS` (8 tool rounds per message) stops a runaway loop, and Stop does not cancel a job that
  already started.

Not covered:

- The model chooses the words of a search, so a page that tells it to search for something from your notes sends those
  words to the search engines (the page's author does not see them). Turn `WEB_ACCESS` off if that matters to you.
- If Obsidian has plugins that run code found in notes (Dataview JS, Templater), a note the agent wrote could run when
  you open it. Keep those off for the folders the agent writes to.
- Except for the agent on Linux (`BUIA_UID` / `BUIA_GID`, set by `setup.sh`), no service sets a `user:`. The agent
  and cogvideo images have a `USER` line (uid 10001); Compose replaces the agent's with `0:0` on Windows, so there the
  agent runs as root inside the container, as do the other services whose image has no `USER` line. What they can
  reach is limited to what `docker-compose.yml` mounts into them.

## Licences

BUIA is MIT-licensed (`LICENSE`). It downloads or builds other software and models on your machine and ships none of
them:

- SearXNG (the `searxng` service) is AGPL-3.0. It runs unmodified in its own container, and BUIA only sends it search
  requests.
- llama.cpp and stable-diffusion.cpp are MIT. The NVIDIA CUDA libraries inside the images are under NVIDIA's licence.
- Each model has the licence its authors gave it, on its Hugging Face page. Some restrict how you may use the model or
  its output. Settings does not show licences, so read the model card before you download.

## Running tests

Use Python 3.12, install the agent's hash-pinned dependencies and run the suite from `core/`:

```powershell
python -m pip install --no-deps --require-hashes -r agent/requirements.txt
python -m unittest discover -s tests -v
```

The API tests need FastAPI and HTTPX, so install the locked agent requirements first: otherwise those tests are skipped
and hide missing coverage (`--no-deps`: the lock already lists every package). GitHub Actions
(`.github/workflows/tests.yml`) runs the suite this way on Linux and Windows for every push to `main` and every pull
request, on Windows also parses `setup.ps1` with Windows PowerShell, and on Linux runs ShellCheck on `setup.sh`.
`test_setup_sh.py` and `test_setup_ps1.py` run the real setup scripts against stand-ins for docker, git and nvidia-smi
(the PowerShell one needs `pwsh` or, on Windows, `powershell`, and a free port 8000). A separate Linux job validates
`docker-compose.yml` with every profile on and starts the agent image alone (no GPU), checking `/api/health` and the
logo and icon mounts. `test_sd_run.py` exercises the Linux container supervisor and is skipped on Windows. In the agent
container only `test_sd_job.py` can run from a copied `tests` directory, because the other tests locate source files
relative to the repository layout. Compose reports agent readiness through `/api/health` (HTTP 503 until llama-server is
ready); the setup script waits up to two minutes and, if it is not reached, warn and print the service status and recent
logs.

### Mutation testing

Passing tests do not show that they would notice a bug. `tools/mut_module.py` changes one thing at a time in one module
(a comparison, `and`/`or`, a number plus or minus one, a returned value) in a scratch copy of the repository and runs the
tests you name; a change that no test notices is a survivor, and the list of survivors by line is the list of behaviour
the tests do not pin down (some are equivalent, such as a timeout value). Run it in the same environment as the tests,
from anywhere inside the repository:

```powershell
python tools/mut_module.py core/agent/auth.py test_auth.py,test_video_api.py --jobs 4 --out mutation-auth.json
```

The unmutated copy runs first and must pass with every test running: a test file that skips itself (a missing package,
or a Linux-only test on Windows; add `--allow-skips` for the latter) would otherwise make every mutant survive. A control
run that fails names the test and its error, and one still going after 15 minutes (or `--timeout`) is stopped and shows
where each thread was. `--lines
A-B` and `--limit N` narrow the run. `--covered mutation-cov.json` skips lines no test executes (`pip install coverage`,
then, from the repository root, `coverage run --source=core -m unittest discover -s core/tests` and
`coverage json -o mutation-cov.json`). `--only mutation-auth.json`
tries the survivors of an earlier result again after you added tests and scores the whole earlier run; after an edit of the
module, the mutants of the statements you changed are reported as not found (run those lines with `--lines`). A run that finds
no free port (WinError 10048 on Windows, with many jobs) does not count as a kill: it is tried again alone. A module
the size of `agent.py` takes hours on a
laptop (every mutant runs the chosen tests once, `--jobs` runs that many at once; a mutant that times out while jobs run in
parallel is tried once more alone before it counts as a timeout); `auth.py` takes a few minutes.
`--out`, `--only` and `--covered` must name files inside the current folder, and results named `mutation-*.json` are
git-ignored. `tests/test_mut_module.py` tests the tool itself.

## Updating dependencies

`agent/requirements.txt` is a lock file: every package is pinned with hashes and installed with `--require-hashes`, so a
rebuild installs exactly those files or fails; `agent/requirements.in` lists the direct dependencies. To upgrade on
purpose, regenerate the lock inside the Python image the agent runs on (`--upgrade` moves every pin to the newest
version; without it pip-compile keeps the existing pins), then rebuild and try the chat, a tool call and an image:

```powershell
docker run --rm -v "${PWD}/agent:/w" -w /w python:3.12-slim sh -c "pip install -q pip-tools && pip-compile -q --upgrade --generate-hashes --strip-extras requirements.in"
docker compose up -d --build agent
```

`cogvideo/requirements.txt` is a lock file of the same kind (PyTorch with its CUDA libraries, Diffusers, Transformers;
Linux, Python 3.12). pip-compile downloads every wheel (several GB), so give Docker room:

```powershell
docker run --rm -v "${PWD}/cogvideo:/w" -w /w python:3.12-slim sh -c "pip install -q pip-tools && pip-compile -q --upgrade --generate-hashes --strip-extras --allow-unsafe requirements.in"
docker compose up -d --build cogvideo
```

(`--allow-unsafe` keeps `setuptools` in the file: torch needs it and `python:3.12-slim` does not ship it.) The file in
the repo was generated from pip's resolution plus PyPI's hashes instead. It has been built and run on the 8 GB laptop: a
finished video (timing in the CogVideoX section).

The base image `python:3.12-slim` (`agent/Dockerfile` and `cogvideo/Dockerfile`) and the `searxng/searxng` image
(`docker-compose.yml`) are pinned by digest, like the llama image, so a rebuild starts from the same ones. To move one
on purpose, replace its digest with the `Digest:` line of `docker buildx imagetools inspect <image>` (in both
Dockerfiles together) and rebuild. The `sd` image is the exception: stable-diffusion.cpp's own Dockerfile starts from
two `nvidia/cuda` tags and installs packages with apt, and this repository does not pin them.

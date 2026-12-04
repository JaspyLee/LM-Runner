# AGENTS.md — Wiring Modular Runners into LM-Runner

This guide is written for **AI coding agents** (and developers) adding, swapping, or removing an inference backend ("runner") in **LM-Runner**.

LM-Runner assumes **one active GPU-heavy runner at a time** (exclusive GPU ownership) plus an always-on lightweight HTTP bridge on `127.0.0.1:8089`. Every runner is just a local process exposing an OpenAI-compatible HTTP API (`/v1/chat/completions`, `/v1/models`, and a health endpoint).

---

## 1. Quickest Path: Drop-In Runner Plugin (`runners/*.json`)

For any OpenAI-compatible runner that you start externally (such as **vLLM**, **Ollama**, **llama-server**, or **oMLX**), you do **not** need to edit core code at all:

1. Copy a starter template from `runners/templates/` (e.g., `runners/templates/vllm.json`) into `runners/<name>.json`.
2. Set `"enabled": true`, `"host": "127.0.0.1"`, `"port"`, `"health_path"`, `"api_prefix"`, and `"proxy_alias"`.
3. Restart `gufo-search-bridge.py`.

`runner_registry.py` automatically probes your runner, registers `/proxy/<proxy_alias>/*` in `remote_web.py`, surfaces it under **Settings → Agents & Plugins**, and routes requests to it through the unified `:8089/v1` and `/v1/messages` agent proxy (`agent_proxy.py`).

---

## 2. Full Tray-Managed Integration (4-File Contract)

When you also want LM-Runner's Windows tray orchestrator to **spawn, stop, and exclusively swap VRAM** for a new runner `<name>` (e.g., `vllm`, `ollama`, `sglang`, `llamacpp`, `gufo`, `halobox`, `lemonade`, `mlx`), wire these four places:

| Step | File | Responsibility |
| --- | --- | --- |
| **1. Launcher** | `start-<name>.ps1` (or `.cmd`/`.sh`) | Starts the backend binary on its dedicated loopback port, waits for health, writes a small running-state file if needed. |
| **2. Orchestrator** | `qwen-tray.ps1` | Registers `<name>` in `$script:runner` (`runner.txt`), handles `Stop-<OtherRunners>` before `Start-<Name>`, listens to `gufo-control.txt` commands from the web UI, and polls live status/TPS for the tray icon. |
| **3. Bridge & Proxy** | `gufo-search-bridge.py` | Exposes model discovery + estimated VRAM size in `GET /gufo`, forwards control actions (`POST /gufo`) into `gufo-control.txt`, and proxies `/<name>/v1/*` (or `/v1/*`) for remote/PWA clients (`remote_web.py`). |
| **4. Web UI** | `lm-chat.html` | Adds `<name>` to the model selector (`#engineSel` / `#chatModel`), maps `engineKey()` -> API base URL, and respects `fitsVram` gating for 64 GB / 96 GB unified memory profiles. |

---

## 2. Port & Control Protocol Conventions

| Component | Default Loopback Address | Notes |
| --- | --- | --- |
| **Bridge + Web UI** | `http://127.0.0.1:8089` | Serves `lm-chat.html`, `/mascot/*`, `/gufo`, `/search`, `/fetch`, `/extract`, `/agent/*`, and authenticated remote PWA proxies. |
| **Gufo** | `http://127.0.0.1:8080` | Health: `GET /ready`. |
| **halo-box / llama.cpp** | `http://127.0.0.1:8083` | Health: `GET /health`, telemetry: `GET /slots`. |
| **Lemonade** | `http://127.0.0.1:13305` | Health: `GET /api/v1/health`, models: `GET /api/v1/models`, load/unload: `POST /api/v1/load`, `POST /api/v1/unload`. |
| **New Custom Runner** | Pick an unused port (e.g. `8085`, `11434`) | Bind strictly to `127.0.0.1` — never `0.0.0.0`. Remote access goes through `remote_web.py` on port `8089` with passcode + signed cookie auth. |

### Inter-Process Control (`gufo-control.txt` & `runner.txt`)

- **`runner.txt`** persists the active runner across restarts as a pipe-delimited single line:
  ```text
  <runner>|<lemonadeModel>|<lemonadeBackend>|<haloboxModel>|<haloboxMode>
  ```
- **`gufo-control.txt`** is a one-shot command drop file written by `gufo-search-bridge.py` (`POST /gufo`) and polled/consumed by `qwen-tray.ps1`. Add a new verb (e.g. `runner:<name>:<model>`) to switch cleanly from either the web UI or tray menu.

---

## 3. Step-by-Step Recipe for Adding a New Runner

### Step 1 — Create `start-<name>.ps1`
- Accept `-Model`, `-Port`, `-Context` (with sensible defaults).
- Resolve paths relative to `$PSScriptRoot` (avoid hardcoded user directories).
- Pass GPU/NPU environment variables explicitly (e.g., `GUFO_NPU_DIR`, `CUDA_VISIBLE_DEVICES`, `HIP_VISIBLE_DEVICES`).
- Bind strictly to `127.0.0.1:$Port`.

### Step 2 — Register in `qwen-tray.ps1`
1. Add `Stop-<Name>` to cleanly terminate only your runner's process tree (match by PID or executable path under `$root\<name>\*`).
2. Before launching `<name>`, call `Stop-Server`, `Stop-Halobox`, `Unload-Lemonade` (and any other runner stoppers) so VRAM is 100% free before loading weights.
3. Add a `Start-<Name>` helper that spawns `start-<name>.ps1` hidden, updates `runner.txt`, and sets the tray icon to amber (`loading`) until the runner's health endpoint returns HTTP 200.
4. Add a `case` in the `gufo-control.txt` watcher loop so web UI model switches trigger `Start-<Name>`.

### Step 3 — Expose Discovery & Proxy in `gufo-search-bridge.py`
1. Add a lightweight model-discovery helper (scan a local directory for `.gguf` / model dirs, or query the runner's `/v1/models` endpoint) returning `{ name, est_gb, fits_vram }`.
2. Include the runner's model list and live status in the `GET /gufo` JSON payload.
3. In `POST /gufo`, accept your new runner switch command and write it to `CONTROL` (`gufo-control.txt`).
4. Add a proxy route in `remote_web.py` / `gufo-search-bridge.py` (following the existing `/v1/*` and `/halobox/v1/*` pattern) so remote mobile/Tailscale clients never need direct access to backend ports.

### Step 4 — Wire into `lm-chat.html`
1. Search for `engineKey()` and `engineSel` / `chatModel` population logic.
2. Add your runner's option group (tagging options with estimated VRAM so the `64 GB` / `96 GB` toggle greys out oversized models automatically).
3. Map `engineKey()` for `<name>` to its API base URL (`http://127.0.0.1:<port>/v1` locally, or the bridge proxy path when accessed remotely over HTTPS).
4. Optional: add your runner's `/slots` or `/metrics` endpoint to the live telemetry ticker (`#live`) so tokens/sec and KV fill render in real time.

---

## 4. Verification Checklist (Run Before Committing)

- [ ] **Loopback only:** New runner binds to `127.0.0.1` only.
- [ ] **Exclusive GPU swap:** Switching from an existing runner to `<name>` unloads/stops the previous runner first, and switching back cleanly stops `<name>`.
- [ ] **Streaming SSE:** `POST /v1/chat/completions` with `"stream": true` renders tokens live in `lm-chat.html` and supports Abort/Stop mid-generation.
- [ ] **Remote PWA compatibility:** Works through `http://127.0.0.1:8089/` without hardcoded `localhost` CORS errors.
- [ ] **Zero binaries or weights committed:** Add `<name>/` and model directories to `.gitignore`.

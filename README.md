<p align="center">
  <img src="assets/banner.svg" alt="LM-Runner — Local Large Language Model Runner" width="100%"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/L%C2%B3M-Local%20%C2%B7%20Large%20%C2%B7%20Language-a855f7?style=for-the-badge&labelColor=110926" alt="L3M"/>
  <img src="https://img.shields.io/badge/Backends-Modular%20OpenAI%20API-19e6ff?style=for-the-badge&labelColor=110926" alt="Modular Backends"/>
  <img src="https://img.shields.io/badge/Platform-Windows%2011%20%2B%20PWA-c084fc?style=for-the-badge&labelColor=110926" alt="Windows 11 + PWA"/>
  <img src="https://img.shields.io/badge/License-MIT-e879f9?style=for-the-badge&labelColor=110926" alt="MIT License"/>
</p>

> **LM-Runner** (`L³M` — **L**ocal **L**arge **L**anguage **M**odel) is a lightweight, zero-framework local AI workstation shell: a cyberfuture glassmorphic web UI (`lm-chat.html`), a local Python bridge with tool execution & remote Tailscale passcode auth (`gufo-search-bridge.py` + `remote_web.py`), and a Windows system-tray orchestrator (`qwen-tray.ps1`) that cleanly swaps **any modular OpenAI-compatible inference runner** on a single GPU/APU.

> **Clean Repository Notice:** This repository contains **source code only**. All model weights (`.gguf`), inference runner binaries (`gufo`, `llama.cpp`, `halo-box`, `Lemonade`), licensed Live2D SDK / character art assets, API keys, and chat histories have been stripped. Follow the guides below to wire in your preferred runners and mascots.

---

## Architecture

```
                         ┌──────────────────────────────────────────────┐
                         │           lm-chat.html (PWA / Web UI)        │
                         │  Cyberfuture · Dark · Light · Live Telemetry │
                         │  Mobile & Foldable Ready · Live2D Mascot Slot│
                         └──────────────────────┬───────────────────────┘
                                                │ HTTP / SSE (+ Optional Tailscale Cookie Auth)
                         ┌──────────────────────▼───────────────────────┐
                         │      gufo-search-bridge.py (127.0.0.1:8089)  │
                         │  • /v1/* proxy      • /extract (PDF/Office)  │
                         │  • /search & /fetch • /agent/* workspace     │
                         │  • /mascot/* static • /gufo control relay    │
                         └──────────┬───────────────────────┬───────────┘
                                    │ gufo-control.txt      │ OpenAI /v1/*
                         ┌──────────▼──────────┐            │
                         │   qwen-tray.ps1     │            │
                         │ Windows System Tray │            │
                         │ Live TPS · VRAM Gate│            │
                         └──────────┬──────────┘            │
                                    │ spawns / swaps        │
        ┌───────────────────────────┼───────────────────────┼───────────────────────┐
        ▼                           ▼                       ▼                       ▼
  [Runner A: Gufo]         [Runner B: llama.cpp /     [Runner C: Lemonade]    [Your Custom Runner]
   (port 8080)              halo-box] (port 8083)      (port 13305)            (see AGENTS.md)
```

---

## Highlights

- **Single-File Cyberfuture Web UI (`lm-chat.html`)** — Zero build step. Includes Light, Dark, and Cyberfuture themes, context-window meter + one-click chat compaction, prompt presets, drag-and-drop Office/PDF/folder attachment extraction, web search & page reader, sandboxed agent file tools, and a live server telemetry drawer.
- **Harness X-Ray & Loop Protection** — Click **`🔍 Inspect`** on any reply to view round-by-round tool calls, exact prompt/tool payloads, MTP speculative stats, and **KV Prefix Cache hit rate (%)**. Cleanly separates intermediate tool narration from final markdown answers, and guards against runaway `"But wait..."` reasoning loops with one-click **Skip thinking & answer**.
- **Unified Local Agent Proxy (`agent_proxy.py` on `:8089`)** — Exposes both **OpenAI `/v1/chat/completions`** and **Anthropic `/v1/messages`** (full streaming SSE translation) on one stable port so **Claude Code, Cline, OpenCode, Aider, and Cursor** plug straight into whichever local runner is live. Includes deterministic tool sorting & slot pinning for KV cache stability, local tool-call JSON repair middleware, role aliases (`auto`, `planner`, `coder`, `fast`), optional on-demand runner switching, and live proxy traces (`GET /traces`).
- **In-App Model Hub & GGUF Auto-Profiler (`runner_registry.py`)** — Search Hugging Face GGUF repos (with Unsloth dynamic quants prioritized), preview **64 GB / 96 GB VRAM fit** and **tool-calling quant quality** *before* downloading, stream-download with resume + MTP/mmproj sidecars, and zero-copy NTFS hardlink weights across runners.
- **Autonomous Continuous Coding Engine (`lm_coder.py` + `project_context.py` + `safety_policy.py` + `lm-coder.cmd` + Settings → Auto-Coder)** — Hands-off local coding loop built and benchmarked on `Qwen4-35B-A3B` (Gufo XDNA2 NPU & Halo-Box) + `Chadrock 35B`:
  - **Claude Code & Antigravity Workspace UX in LM-Chat (`/` Palette + `@` Mentions):** Type `/` in LM-Chat for interactive `/plan` (read-only Plan Mode with one-click Approve & Execute), `/review` (standalone Angel Security & Correctness audit on uncommitted `git diff` + one-click Auto-Fix), `/test`, `/undo` (Time-Travel Checkpoints), `/diff`, `/compact`, `/init` (auto-generate `LM.md`), `/memory`, `/doctor` (live runner + XDNA2 NPU + VRAM diagnostics), `/coder`, and `/clear`. Type `@` for fuzzy workspace file autocomplete plus `@git:diff`, `@git:status`, `@tree`, and `@memory`.
  - **Project Memory, Rules & Lifecycle Hooks (`project_context.py`):** Auto-discovers `LM.md`, `CLAUDE.md`, `AGENTS.md`, `.lm-coder/rules/*.md`, and persistent `.lm-coder/memory.json` (`remember_fact`), supports `.lm-coder/hooks.json` (`pre_tool`, `post_edit`, `post_verify`, `on_milestone_done`, `on_angel_veto`), and creates named Time-Travel Checkpoints (`.lm-coder/checkpoints/`) after every milestone.
  - **Isolated Research Subagents, Smart Auto-Compaction & Git Worktrees:** Includes read-only `spawn_subagent` delegation (keeping the main coder's KV prefix clean), automatic context compaction for marathon overnight sessions, built-in tool-call JSON repair middleware, and `--worktree` / **🌿 Git Worktree** branch isolation so `main` stays untouched until tests + Angel audit pass.
  - **Safe Auto-Code Mode:** Shared server-authoritative command classifier (`safe` / `ask` / `deny`) auto-runs local tests, linters, compilers, and read-only `git` checks with zero click interruptions while pausing or blocking destructive, network, privilege, or shell-chaining commands (`⚡ Safe auto` pill in Agent mode + policy tiers in Auto-Coder).
  - **😇 Angel / 😈 Devil Dual-Agent Paradigm (`--mode angel-devil`):** Pairs an unconstrained/abliterated **Devil** builder (`temp=0.65`) with an aligned **Angel** security & correctness auditor (`temp=0.15`) featuring programmatic **Anti-Test-Tampering detection**, `approve`, `revise` (with automatic Angel Override fallback), and `veto` (automatic checkpoint rollback + safe Angel rebuild). Auto-detects simultaneous aligned + abliterated live runners (e.g., **Gufo XDNA2 NPU `qwen4-35b` on `:8080` + `Chadrock 35B` on `:8084` fitting together in `52.7 GB` VRAM**!).
  - **Continuous Backlog & Native Folder Picker:** Native Windows folder browser (`📁 Browse…`), auto-detection of verify commands and `.lm-coder/backlog.md`, pre-milestone checkpoints + auto-rollback, and `.lm-coder/journal.md` logging.
- **Research Harness 2.0 & Git-Aware Workspace Agent (`brave-search-mcp.py` + `workspace_git.py`)** — Configurable search budget, parallel read-only tool execution, automatic Reddit `.json` fallback (bypassing HTML 403s), SEO future-date advisories, Aider-style `repo_map`, unified inline diffs with one-click **Revert**, and approval-gated `run_command`.
- **Declarative Runner Plugins (`runners/*.json`)** — Drop a JSON manifest into `runners/` (templates included for `llama.cpp`, `vLLM`, `Ollama`, and `oMLX`) to auto-register proxy routes, health probes, and unified routing—no core edits needed. See **[`AGENTS.md`](AGENTS.md)**.
- **Mobile, Tablet & Foldable PWA Ready** — Responsive layout with `viewport-fit=cover`, standalone Apple Web App support, fold-aware Viewport Segments / Device Posture CSS, and remote HTTPS access via Tailscale Serve (`remote_web.py` + `setup-remote-tailscale.ps1`) with PBKDF2-hashed passcode authentication and an in-app Profile & Access passcode manager.
- **Exclusive Single-GPU Tray Orchestrator (`qwen-tray.ps1`)** — Live tokens/sec icon in the Windows notification area, per-model VRAM profile gating (`64 GB` / `96 GB` unified memory modes), multi-model Gufo (+ Two-Bank XDNA2 NPU) / halo-box / Lemonade switching, and wake-lock while generating.
- **Bring-Your-Own Live2D Mascot** — Optional animated corner companion with mood expressions, lip-sync, pointer gaze, per-character size/height sliders, bottom gradient veil, and behind-grid layering.

---

## Quick Start

1. **Create a Python environment & install bridge dependencies:**
   ```powershell
   python -m venv mcp-venv
   .\mcp-venv\Scripts\pip install -r requirements.txt
   ```
2. **Wire in at least one inference runner** (see [Wiring Modular Runners](#wiring-modular-runners) and [`AGENTS.md`](AGENTS.md)) and place your `.gguf` models in your runner's model folder.
3. **Optional — Brave Search API key:** Put your Brave Search key in `brave-api-key.txt` in the repo root (gitignored) to enable the **Web search** pill.
4. **Launch LM-Runner:**
   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File .\qwen-tray.ps1
   ```
   Or run the bridge directly for UI-only development:
   ```powershell
   .\mcp-venv\Scripts\python.exe .\gufo-search-bridge.py
   ```
   Then open `http://127.0.0.1:8089/`.
5. **Optional — Secure Remote Access (Tailscale HTTPS):**
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\setup-remote-tailscale.ps1 -NewPasscode "Your-Strong-Passcode"
   ```

---

## Wiring Up Mascot Art Folders

All proprietary Live2D SDK runtimes and licensed character models have been stripped from this repository. The mascot system automatically stays quiet until you supply the runtime libraries and your own licensed character files under `mascot/`.

### 1. Required Runtime Libraries (`mascot/`)

Download and place these three client-side libraries directly in `mascot/` (check each project's license before use):

| File | Source |
| --- | --- |
| `mascot/pixi.min.js` | [PixiJS v6](https://github.com/pixijs/pixijs) (`pixi.js` v6.x browser bundle) |
| `mascot/live2dcubismcore.min.js` | [Live2D Cubism SDK for Web](https://www.live2d.com/en/sdk/download/web/) (`Core/live2dcubismcore.min.js`) |
| `mascot/cubism4.min.js` | [pixi-live2d-display](https://github.com/guansss/pixi-live2d-display) (`dist/cubism4.min.js`) |

> `mascot/haru-look.js` (our MIT-licensed procedural SVG hair/hat/eyewear overlay module) is already included.

### 2. Character Folder Layout

`gufo-search-bridge.py` serves everything inside `mascot/` at `/mascot/*`. Place your licensed Live2D Cubism 4 (`.model3.json` + `.moc3` + textures + motions/expressions) folders like this:

```text
mascot/
├── pixi.min.js
├── live2dcubismcore.min.js
├── cubism4.min.js
├── haru-look.js                  # included (procedural SVG accessories)
├── haru-full/                    # default character slot ("haru")
│   ├── Haru.lite.model3.json     # (or rename/point CHARS.haru.file to your .model3.json)
│   ├── Haru.moc3
│   ├── Haru.2048/                # texture atlas PNGs
│   ├── expressions/
│   └── motions/
└── chars/                        # additional selectable characters
    ├── MyChar/
    │   ├── MyChar.model3.json
    │   ├── MyChar.moc3
    │   └── ...
    └── ...
```

### 3. Registering Characters in `lm-chat.html`

Open `lm-chat.html` and locate `const CHARS = { ... };`. Each entry maps an ID to a relative path inside `mascot/`:

```js
const CHARS = {
  mychar: {
    name: 'MyChar',
    file: 'chars/MyChar/MyChar.model3.json', // relative to /mascot/
    zoom: 0.9,                               // optional: scale head framing
    fit: false,                              // true = fit whole figure instead of eye-framing
    mirror: false,                           // true = flip horizontally
    exp: {                                   // optional: map LM Chat moods -> expression names
      happy: 'Smile',
      surprised: 'Surprised',
      sad: 'Sad',
      no: 'Angry',
    },
  },
};
```

Reload `lm-chat.html` and click **`✦`** in the top bar to toggle your character, adjust **Size** / **Height**, enable the **Bottom gradient veil**, or place the mascot **Behind cyber-grid & text**. See [`mascot/README.md`](mascot/README.md) for the quick checklist.

---

## Wiring Modular Runners

LM-Runner is intentionally backend-agnostic: any inference engine that exposes an OpenAI-compatible `/v1/chat/completions` + `/v1/models` API can be plugged in.

- Launcher templates included (bring your own binaries & weights):
  - `start-qwen.ps1` — template for [`gufo`](https://github.com/mikealanni/gufo) / [`gufo-windows`](https://github.com/JaspyLee/gufo-windows) (port `8080`)
  - `start-halobox.ps1` — template for `llama.cpp` / `halo-box` (`llama-server.exe`, port `8083`)
  - `start-lemonade.cmd` — template for `Lemonade` (`lemond.exe`, port `13305`)
- **For AI Coding Agents & Contributors:** Read **[`AGENTS.md`](AGENTS.md)** for the exact 4-file integration contract (`start-<runner>.ps1` → `qwen-tray.ps1` → `gufo-search-bridge.py` → `lm-chat.html`), port allocation, VRAM-gating hooks, and smoke-test checklist to wire in any new runner cleanly.

---

## Repository Contents

| Path | Purpose |
| --- | --- |
| `lm-chat.html` | Single-file chat UI, themes, context compaction, attachments, telemetry, mascot canvas |
| `gufo-search-bridge.py` | Local HTTP bridge (`127.0.0.1:8089`), OpenAI proxy, doc extraction, web search, agent tools |
| `remote_web.py` | Remote Tailscale passcode + signed cookie auth, Apple PWA manifest & icon server |
| `qwen-tray.ps1` | Windows system-tray controller, live TPS icon, single-GPU runner switcher, VRAM profile toggle |
| `start-qwen.ps1`, `start-halobox.ps1`, `start-lemonade.cmd` | Modular runner launcher templates (no binaries/models bundled) |
| `setup-remote-tailscale.ps1` | Optional Tailscale Serve HTTPS + passcode setup script |
| `brave-search-mcp.py`, `desktop-mcp.py` | Optional MCP servers for web search and desktop automation |
| `agent_code.py`, `pair_agent.py`, `*_tools.py` | Optional coding/creative agent helpers |
| `mascot/README.md`, `mascot/haru-look.js` | Mascot folder instructions + MIT procedural SVG accessory module |
| `AGENTS.md` | Agent-focused blueprint for wiring any new modular inference runner |

---

## License

MIT — see [`LICENSE`](LICENSE). Third-party inference engines, model weights, and Live2D SDK/character assets you add locally remain subject to their respective licenses.

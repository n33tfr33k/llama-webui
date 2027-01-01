<p align="center">
  <img src="./assets/readme/hero.svg" width="100%"
       alt="llama-webui — a modified version of llama.cpp's chat UI served standalone by one stdlib Python proxy, in front of any OpenAI-compatible backend.">
</p>

**a modified version of llama.cpp's Web UI, without llama.cpp.** One 1030-line stdlib Python server serves the [Svelte 5 chat interface from llama.cpp](https://github.com/ggml-org/llama.cpp/tree/master/tools/server/webui), rebuilt with this fork's features baked in, and proxies `/v1/*` to any OpenAI-compatible backend — mlx-lm, llama.cpp, basalt, strata, vLLM, Ollama, OpenRouter, or your own. For a list of this fork's features, see [What you get](#what-you-get) below.

![A real conversation in the Web UI served by this project](assets/readme/chat-dark.png)

*`server.py` in front of a local OpenAI-compatible backend: sidebar folders, saved system prompts, KaTeX, highlighted code, a collapsible reasoning panel and live tokens/sec. No llama.cpp process behind it.*

## Run it

```bash
git clone https://github.com/shivam2014/llama-webui.git
cd llama-webui

# a local backend
python3 server.py --backend http://localhost:8080

# or a hosted provider — the key stays on the server
python3 server.py --backend https://openrouter.ai/api/v1 --backend-api-key sk-or-v1-...

# then open http://localhost:3000
```

No build step, no Node.js, no `pip install`. Python 3.10+ standard library only.

## Run it with Docker

A slim image running `server.py` as a non-root user — useful when you want the UI
without a Python toolchain on the host:

```bash
cd llama-webui

# Only needed when the backend requires an API key
cp .env.example .env && chmod 600 .env

# Chat history is bind-mounted from ./conversation_data; the container runs
# as uid 10001, so create the directory with an owner it can write to
sudo install -d -m 0700 -o 10001 -g 10001 conversation_data

docker compose up -d --build
curl localhost:3000/health        # {"status":"ok", ...}
```

Repeat `--build` after changing `Dockerfile`, `server.py` or `public/`: plain
`docker compose up -d` reuses the existing image, so edits look like they did nothing.

`--backend` defaults to `http://localhost:8080`, and inside a container `localhost`
is the container itself — the UI loads happily while every chat request fails. Point
it at a real backend, in `.env` or in `docker-compose.yml`:

```yaml
services:
  llama-webui:
    environment:
      # A backend on this host (Linux needs the extra_hosts entry to resolve the name)
      LLAMA_WEBUI_BACKEND: "http://host.docker.internal:8080"
      # …or one on another machine: "http://192.0.2.10:8080" (example address)
    extra_hosts:
      - "host.docker.internal:host-gateway"
```

Both lines matter: `extra_hosts` only gives the name an address, while the backend
decides whether anything answers. If chat fails, the error names the missing piece —
`Name does not resolve` (or `Name or service not known`) means `extra_hosts` is absent,
`Connection refused` means the backend is bound to `127.0.0.1` instead of `0.0.0.0`,
which no Docker setting fixes.
Both settings are unnecessary if the container uses `network_mode: host`, where
`localhost` really is the host.

`.env` is git-ignored and in `.dockerignore`, so a key reaches the container at
runtime without entering git or an image layer. The container binds `0.0.0.0:3000`
and is published on host port `3000` — retune `ports:` in `docker-compose.yml` if
that is taken.

Chat history is stored at `/app/conversation_data` inside the container and
bind-mounted to `./conversation_data` beside the compose file, so chats survive
rebuilds. The container runs as uid 10001 and `server.py` exits rather than
run with an unwritable data directory, so create the host directory with that
owner once:

```bash
sudo install -d -m 0700 -o 10001 -g 10001 conversation_data
```

## What you get

llama.cpp's Web UI, rebuilt with this fork's features on top and served without
llama.cpp's C++ server:

- Streaming chat with live tokens/sec, token counts and context usage
- Reasoning and thinking panels from Qwen, DeepSeek and other reasoning models
- Markdown, syntax highlighting and KaTeX math
- Conversation branching, editing, regeneration, deletion
- Folders to organize conversations in the sidebar
- Saved system prompts, reusable across chats
- Import and export of conversations as JSON
- File attachments: images, PDF, audio, plain text
- Dark and light themes, following the system preference
- A model selector populated from the backend's `/v1/models`
- Keyboard shortcuts
- Chat history stored server-side, so every device sees the same conversations

![The same conversation in light theme](assets/readme/chat-light.png)

*Same conversation, light theme. The theme follows the system preference until you pin one in settings.*

## Why this exists

MLX is excellent on Apple Silicon but had no polished chat UI. llama.cpp's Web UI is clean and feature-rich, yet it ships tightly coupled to llama.cpp's own server. This separates the two, so an mlx-lm, vLLM or Ollama backend gets the same interface llama.cpp users get — plus the folders and saved prompts this fork builds in.

## How it works

- **Static files** — the Svelte 5 UI (`index.html`, `bundle.js`, `bundle.css`), built from llama.cpp's Web UI with this fork's patch applied, is served from `public/`.
- **API proxy** — every `/v1/*` request is forwarded to `--backend`.
- **SSE injection** — the proxy adds `timings` (tokens/sec stats) and renames `delta.reasoning` to `delta.reasoning_content`, so backends using OpenAI's field naming work unchanged.
- **Line-by-line streaming** — each SSE event is forwarded as it arrives, with no batching.
- **Model discovery** — `/props` reports the model discovered from the backend's `/v1/models`.
- **Chat history** — `/history/*` endpoints keep conversations, folders and saved prompts in a SQLite database under `--data-dir`, shared by every device that loads the UI.
- **Stubs** — `/slots` returns a minimal response for interface compatibility.

## Usage

```
python server.py [OPTIONS]
```

| Option | Default | Env var | Description |
|---|---|---|---|
| `--host` | `127.0.0.1` | `LLAMA_WEBUI_HOST` | Bind address |
| `--port` | `3000` | `LLAMA_WEBUI_PORT` | Listen port |
| `--backend` | `http://localhost:8080` | `LLAMA_WEBUI_BACKEND` | Backend API URL |
| `--backend-api-key` | none | `LLAMA_WEBUI_BACKEND_API_KEY` | API key for the backend, kept server-side |
| `--backend-api-key-header` | `Authorization` | `LLAMA_WEBUI_BACKEND_API_KEY_HEADER` | Header carrying that key; `Authorization` is sent as `Bearer <key>` |
| `--vision` | off | `LLAMA_WEBUI_VISION=1` | Enable vision (image upload) |
| `--audio` | off | `LLAMA_WEBUI_AUDIO=1` | Enable audio (voice input) |
| `--ctx-size` | `8192` | `LLAMA_WEBUI_CTX_SIZE` | Default context window |
| `--data-dir` | `conversation_data` | `LLAMA_WEBUI_DATA_DIR` | Directory holding the server-side chat history (SQLite) |
| `--no-history` | off | `LLAMA_WEBUI_NO_HISTORY=1` | Keep chats in the browser only (IndexedDB), as upstream does |
| `--verbose` / `-v` | off | `LLAMA_WEBUI_VERBOSE=1` | Debug logging |
| `--version` | — | — | Print the version and exit |

```bash
# With mlx-lm
python server.py --backend http://localhost:8080

# With vLLM on another port
python server.py --backend http://localhost:8000 --port 4000

# With vision support (LLaVA and friends)
python server.py --backend http://localhost:8080 --vision

# With a backend that wants a non-Bearer header
python server.py --backend http://localhost:8080 \
    --backend-api-key-header api-key --backend-api-key secret

# Public-facing (put an auth proxy in front)
python server.py --host 0.0.0.0 --port 3000

# Keep history on a disk made for it, or opt out entirely
python server.py --data-dir /var/lib/llama-webui/history
python server.py --no-history
```

## Chat history

Upstream's Web UI keeps conversations in the browser you happened to chat from.
Here they live on the server instead: a SQLite database under `--data-dir`,
shared by every device that loads the UI. Messages — including image and file
attachments — plus sidebar folders and saved system prompts all travel with it.
Preferences stay per-device in the browser: theme, API key, favorite models,
chat defaults.

Pass `--no-history` to opt out and get upstream's behavior back, chats pinned
to each browser.

**Single user, no auth.** Anyone who can reach the port can read and write
every conversation. That makes `--host 0.0.0.0` a bigger deal than it used to
be: it now exposes the whole history, not just whichever browser held it. Put
an authenticating proxy in front if the network is not yours.

**Backups are the data directory.** SQLite runs in WAL mode, so copy it while
the server is stopped, not mid-write:

```bash
docker compose stop
cp -a conversation_data conversation_data.$(date +%F)
docker compose start
```

**Upgrading a browser that has old chats.** If this server's history is still
empty while the browser holds conversations from the browser-only days, the
sidebar shows a one-time banner offering to import them. Nothing moves without
you clicking Import, and dismissing the offer is remembered. The import uses
the standard JSON format, which does not carry folders or saved prompts —
recreate those once, everywhere you expect them.

## Notes

- Client headers, including `Origin`, are forwarded to the backend. If a backend refuses cross-origin requests, chat requests fail with `403`.
- `--backend-api-key` replaces any `Authorization` header the browser sends, and is never logged or exposed by `/props`. Without the flag, the key typed into the UI's API Key setting is forwarded instead.
- The UI is served as static files, so edits to `public/` appear on reload.
- Need several providers at once? Run a gateway such as [LiteLLM](https://docs.litellm.ai/docs/simple_proxy) and point `--backend` at it — this server only needs one OpenAI-compatible URL.

## Updating the UI bundle

The UI in `public/` is **not** stock llama.cpp: it is built from the upstream
revision pinned in [`upstream/BASELINE`](upstream/BASELINE)
with the local changes in [`upstream/webui.patch`](upstream/webui.patch)
applied (server-side conversation history in the UI, conversation folders,
saved system prompts, branding). Copying a vanilla llama.cpp build over
`public/` would silently drop those changes.

To rebuild or bump the upstream version, follow
[`upstream/REBUILD.md`](upstream/REBUILD.md).

## Credits

The UI is a modified version of the [llama.cpp Web UI](https://github.com/ggml-org/llama.cpp/tree/master/tools/server/webui), a Svelte 5 + TailwindCSS 4 application built by the llama.cpp community. All credit for the frontend design, components and original functionality belongs to them.

This repository contributes the standalone Python wrapper around it, plus a
maintained patch to the UI itself:

- a patch to the UI — server-side persistence, folders, saved prompts
  ([`upstream/webui.patch`](upstream/webui.patch))
- serving the UI as static files
- proxying API requests to any OpenAI-compatible backend
- injecting timing data for tokens/sec statistics
- bridging field-naming differences between backends

## Acknowledgments

This project builds upon:
- [llama.cpp](https://github.com/ggml-org/llama.cpp) by The ggml authors (MIT License)
- [llama-webui](https://github.com/shivam2014/llama-webui) by shivam2014 (MIT License)

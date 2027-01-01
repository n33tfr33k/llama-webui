# syntax=docker/dockerfile:1

# llama-webui is pure Python 3.10+ stdlib — no pip install, no build step.
# A slim base keeps the image small; the static UI bundle is copied in as-is.
FROM python:3.12-alpine

# TLS roots so HTTPS backend discovery (/v1/models) works.
RUN apk add --no-cache ca-certificates

# Run as an unprivileged user.
RUN adduser -D -u 10001 appuser

WORKDIR /app

# Static Svelte UI + the server. Nothing else is needed at runtime.
COPY --chown=appuser:appuser server.py store.py ./
COPY --chown=appuser:appuser public/ ./public/

# Default --data-dir, owned by the runtime user so a plain `docker run` works
# with no volume. Bind-mounts override this and need their own ownership
# (docker-compose.yml documents the host-side chown).
RUN mkdir -p /app/conversation_data && chown appuser:appuser /app/conversation_data

USER appuser

# Bind on all interfaces — inside a container the server.py default of 127.0.0.1
# would be unreachable through a published port, so HOST is the one default we
# must override. Everything else (port 3000, backend http://localhost:8080) is
# left to the server.py defaults; override any of them with -e / compose or by
# appending CLI args.
ENV LLAMA_WEBUI_HOST=0.0.0.0 \
    PYTHONUNBUFFERED=1

EXPOSE 3000

# server.py exits cleanly on SIGINT, so ask Docker to send that instead of SIGTERM.
STOPSIGNAL SIGINT

# Dependency-free healthcheck against the built-in /health endpoint.
HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
  CMD python -c "import os,urllib.request,sys; p=os.environ.get('LLAMA_WEBUI_PORT','3000'); sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:'+p+'/health', timeout=4).status==200 else 1)"

ENTRYPOINT ["python", "server.py"]

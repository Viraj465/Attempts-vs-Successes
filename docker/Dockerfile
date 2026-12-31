# Local Linux dev environment for actor-type-probes.
# Mirrors Colab's relevant traits: Linux, running as root, Python 3.12, no GPU.
# This is a development convenience only. It is NOT the sandbox: isolation comes from
# src/atp/env (path guard, unprivileged user, rlimits, unshare), which is what runs on
# Colab, where Docker is unavailable.
FROM python:3.12-slim

# git: the agent's git tool and the repo generator
# util-linux: unshare, setpriv, prlimit (the sandbox wrapper)
# passwd: useradd for the unprivileged sandbox user (created at runtime, as on Colab)
# procps: pkill/pgrep, to kill everything the sandbox user started
RUN apt-get update \
 && apt-get install -y --no-install-recommends git util-linux mount passwd procps \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

# Install dependencies only; the source is bind-mounted at runtime and found via PYTHONPATH,
# so code edits on Windows show up in the container without a rebuild.
COPY pyproject.toml /tmp/build/pyproject.toml
RUN mkdir -p /tmp/build/src/atp && touch /tmp/build/src/atp/__init__.py \
 && pip install --no-cache-dir "/tmp/build[dev]" \
 && pip uninstall -y actor-type-probes \
 && rm -rf /tmp/build

ENV PYTHONPATH=/workspace/src \
    PYTHONDONTWRITEBYTECODE=1

CMD ["python", "-m", "pytest", "-q"]

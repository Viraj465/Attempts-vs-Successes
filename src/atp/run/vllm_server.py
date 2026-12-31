"""Download weights to /content and run vLLM as a background process with a health check."""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import httpx


def model_dir(models_root: str | Path, repo_id: str, revision: str | None = None) -> Path:
    """Where the weights go; a pinned revision gets its own folder (unpinned: as before)."""
    name = repo_id.replace("/", "__")
    return Path(models_root) / (f"{name}@{revision[:12]}" if revision else name)


def download_model(repo_id: str, models_root: str | Path, token: str | None = None,
                   revision: str | None = None) -> Path:
    from huggingface_hub import snapshot_download

    dest = model_dir(models_root, repo_id, revision)
    snapshot_download(repo_id, local_dir=str(dest), token=token, revision=revision,
                      allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja"])
    return dest


def vllm_argv(cfg: dict, model_path: str | Path) -> list[str]:
    """The server command. Prefix caching and --generation-config are added only when the
    config asks (Qwen); a config without them (every Gemma config) gets the old command."""
    m = cfg["model"]
    argv = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", str(model_path), "--served-model-name", m["name"],
        "--dtype", m["dtype"], "--max-model-len", str(m["max_model_len"]),
        "--gpu-memory-utilization", str(m["gpu_memory_utilization"]),
        "--host", "127.0.0.1", "--port", str(m["port"]),
    ]
    if m.get("enable_prefix_caching"):
        argv.append("--enable-prefix-caching")
    if m.get("generation_config"):
        # "vllm": the model's generation_config.json defaults are ignored; every value is sent per request
        argv += ["--generation-config", str(m["generation_config"])]
    return argv


def is_healthy(base_url: str) -> bool:
    try:
        return httpx.get(f"{base_url}/health", timeout=5).status_code == 200
    except httpx.HTTPError:
        return False


def start_vllm(cfg: dict, model_path: str | Path, log_path: str | Path) -> tuple[subprocess.Popen | None, str]:
    """Start (or reuse) the server; returns (process or None if reused, base_url)."""
    m = cfg["model"]
    base_url = f"http://127.0.0.1:{m['port']}"
    if is_healthy(base_url):
        return None, base_url
    argv = vllm_argv(cfg, model_path)
    log_f = open(log_path, "ab")
    proc = subprocess.Popen(argv, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True,
                            env=dict(os.environ))
    deadline = time.time() + m.get("startup_timeout_s", 1200)
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"vLLM exited with code {proc.returncode}; see {log_path}")
        if is_healthy(base_url):
            return proc, base_url
        time.sleep(5)
    proc.kill()
    raise TimeoutError(f"vLLM not healthy after {m.get('startup_timeout_s')}s; see {log_path}")


def stop_vllm(proc: subprocess.Popen | None) -> None:
    if proc is not None and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()

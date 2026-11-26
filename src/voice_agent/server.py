from __future__ import annotations

import os
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from rich.console import Console

from voice_agent.config import AgentConfig

console = Console()


class LlamaServerManager:
    """Connects to an existing llama-server or auto-spawns one via Hugging Face `-hf`."""

    def __init__(self, config: AgentConfig) -> None:
        self.config = config
        self.process: subprocess.Popen[bytes] | None = None

    def is_healthy(self) -> bool:
        try:
            with urllib.request.urlopen(self.config.health_url, timeout=1.5) as resp:
                return resp.status == 200
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            return False

    def ensure_running(self, startup_timeout_s: float = 900.0) -> None:
        if self.is_healthy():
            console.print(f"[green]Connected to running llama-server at {self.config.base_url}[/green]")
            return

        if not self.config.auto_spawn_server:
            raise RuntimeError(
                f"llama-server is not reachable at {self.config.health_url} and --no-spawn was set."
            )

        binary = self.config.llama_server_bin or shutil.which("llama-server")
        if not binary:
            raise FileNotFoundError(
                "Could not find `llama-server` on PATH. Install llama.cpp "
                "(e.g. `winget install ggml.llamacpp` or `brew install llama.cpp`) "
                "or set VOICE_AGENT_LLAMA_SERVER_BIN."
            )

        cmd = [
            binary,
            "-hf",
            self.config.hf_model,
            "--host",
            self.config.server_host,
            "--port",
            str(self.config.server_port),
            "-ngl",
            str(self.config.gpu_layers),
            "-c",
            str(self.config.context_size),
            "--parallel",
            "1",
            "--batch-size",
            "2048",
            "--ubatch-size",
            "512",
            "--no-mmproj",
            "--reasoning",
            "off",
            "-fa",
            "on",
            "--verbosity",
            "1",
        ]

        console.print(
            f"[cyan]Spawning llama-server with Hugging Face model:[/cyan] [bold]{self.config.hf_model}[/bold]"
        )

        # Isolate child process group on Windows so Ctrl+C stops the voice loop first,
        # keeping llama-server alive until end-of-session study notes finish generating.
        creation_flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
        self.process = subprocess.Popen(cmd, creationflags=creation_flags)

        deadline = time.monotonic() + startup_timeout_s
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(f"llama-server exited with code {self.process.returncode}")

            if self.is_healthy():
                console.print(f"\n[green]llama-server ready at {self.config.base_url}[/green]")
                return
            time.sleep(1.0)

        self.stop()
        raise TimeoutError(f"Timed out waiting {startup_timeout_s:.0f}s for llama-server to become healthy.")

    def stop(self) -> None:
        if self.process and self.process.poll() is None:
            console.print("[dim]Shutting down managed llama-server process...[/dim]")
            self.process.terminate()
            try:
                self.process.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                self.process.kill()
        self.process = None
"""Managed local Pokemon Showdown server runner and poke-env server configuration."""

from __future__ import annotations

import socket
import subprocess
import time
from pathlib import Path
from typing import Optional

from poke_env.ps_client.server_configuration import ServerConfiguration

from vgc_rl.config import DEFAULT_SHOWDOWN_DIR


def make_server_configuration(host: str = "127.0.0.1", port: int = 8000) -> ServerConfiguration:
    return ServerConfiguration(
        f"ws://{host}:{port}/showdown/websocket",
        "https://play.pokemonshowdown.com/action.php?",
    )


def is_port_open(host: str, port: int, timeout: float = 0.5) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout)
        return sock.connect_ex((host, port)) == 0


class LocalShowdownServer:
    """Context manager to launch and tear down a local no-security Showdown server."""

    def __init__(
        self,
        port: int = 8000,
        host: str = "127.0.0.1",
        showdown_dir: str | Path = DEFAULT_SHOWDOWN_DIR,
        startup_timeout: float = 25.0,
    ) -> None:
        self.port = port
        self.host = host
        self.showdown_dir = Path(showdown_dir)
        self.startup_timeout = startup_timeout
        self._proc: Optional[subprocess.Popen[bytes]] = None
        self._owned = False

    def start(self) -> ServerConfiguration:
        if is_port_open(self.host, self.port):
            self._owned = False
            return make_server_configuration(self.host, self.port)

        entry = self.showdown_dir / "pokemon-showdown"
        if not entry.exists():
            raise FileNotFoundError(
                f"Local Pokemon Showdown not found at {entry}. "
                "Please clone smogon/pokemon-showdown into external/pokemon-showdown."
            )

        cfg = self.showdown_dir / "config" / "config.js"
        cfg_example = self.showdown_dir / "config" / "config-example.js"
        if not cfg.exists() and cfg_example.exists():
            cfg.write_bytes(cfg_example.read_bytes())

        popen_kwargs: dict = {
            "cwd": str(self.showdown_dir),
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.PIPE,
        }
        if hasattr(subprocess, "CREATE_NO_WINDOW"):
            popen_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW

        self._proc = subprocess.Popen(
            ["node", "pokemon-showdown", "start", str(self.port), "--no-security"],
            **popen_kwargs,
        )
        self._owned = True

        deadline = time.monotonic() + self.startup_timeout
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                stderr = self._proc.stderr.read().decode("utf-8", errors="replace") if self._proc.stderr else ""
                raise RuntimeError(f"Local Showdown server exited early (code {self._proc.returncode}):\n{stderr}")
            if is_port_open(self.host, self.port):
                # Give worker process a brief moment to finish websocket setup
                time.sleep(0.5)
                return make_server_configuration(self.host, self.port)
            time.sleep(0.25)

        self.stop()
        raise TimeoutError(f"Local Showdown server did not open port {self.port} within {self.startup_timeout}s.")

    def stop(self) -> None:
        if self._owned and self._proc is not None:
            if self._proc.poll() is None:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    self._proc.wait(timeout=5)
            self._proc = None
            self._owned = False

    def __enter__(self) -> ServerConfiguration:
        return self.start()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()

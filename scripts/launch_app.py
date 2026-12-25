"""One-click Windows desktop application launcher for the Gen 9 VGC RL Workbench.

Starts local Pokemon Showdown + FastAPI Workbench in a managed background thread,
automatically opens a clean standalone desktop app window (Edge/Chrome --app mode,
falling back to default browser), and provides a native Tkinter control panel with
clean shutdown of all child processes on exit.
"""

from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path
from typing import Optional

import uvicorn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def _ensure_std_streams() -> Path:
    """When launched via pythonw.exe on Windows, sys.stdout/stderr are None; bind them to a log file."""
    log_dir = PROJECT_ROOT / "outputs" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "workbench_launcher.log"
    if sys.stdout is None or sys.stderr is None:
        stream = open(log_file, "a", encoding="utf-8", buffering=1)
        if sys.stdout is None:
            sys.stdout = stream
        if sys.stderr is None:
            sys.stderr = stream
    return log_file


LAUNCHER_LOG_PATH = _ensure_std_streams()

from vgc_rl.server import is_port_open
from vgc_rl.web.app import create_app

EDGE_CANDIDATES = [
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
]
CHROME_CANDIDATES = [
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
]
PLAYSHOWDOWN_DESKTOP_CANDIDATES = [
    Path(r"D:\GZR\PlayShowdown\Pokemon Showdown\pokemonshowdown.exe"),
]


def find_free_port(preferred: int, host: str = "127.0.0.1", max_tries: int = 20) -> int:
    for p in range(preferred, preferred + max_tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host, p))
                return p
            except OSError:
                continue
    raise RuntimeError(f"No free TCP port found starting from {preferred}")


def open_app_window(url: str, *, prefer_app_mode: bool = True) -> str:
    """Open URL in a frameless Edge/Chrome desktop app window, falling back to default browser."""
    if prefer_app_mode:
        for exe in EDGE_CANDIDATES + CHROME_CANDIDATES:
            if exe.exists():
                try:
                    subprocess.Popen(
                        [
                            str(exe),
                            f"--app={url}",
                            "--window-size=1480,920",
                        ],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    return f"{exe.stem} (App 独立窗口)"
                except Exception:
                    continue
    webbrowser.open(url)
    return "默认浏览器"


def wait_for_workbench_ready(url: str, timeout: float = 35.0) -> Optional[dict]:
    import json

    deadline = time.monotonic() + timeout
    status_url = f"{url.rstrip('/')}/api/status"
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(status_url, timeout=1.5) as resp:
                if resp.status == 200:
                    return json.loads(resp.read().decode("utf-8"))
        except Exception:
            pass
        time.sleep(0.35)
    return None


class ManagedWorkbenchRunner:
    """Runs FastAPI + Uvicorn (and managed local Showdown) on a background thread with clean stop."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        web_port: int = 8080,
        showdown_port: int = 8000,
        checkpoint: Optional[str] = None,
        device: str = "auto",
    ) -> None:
        self.host = host
        self.web_port = web_port
        self.showdown_port = showdown_port
        self.checkpoint = checkpoint
        self.device = device
        self.reused_existing_web = False
        self.reused_existing_sd = False
        self._uvicorn_server: Optional[uvicorn.Server] = None
        self._thread: Optional[threading.Thread] = None
        self.error: Optional[str] = None

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.web_port}"

    def start(self) -> None:
        # Check if Workbench is already running on preferred port
        if is_port_open(self.host, self.web_port, timeout=0.25):
            existing = wait_for_workbench_ready(self.url, timeout=1.5)
            if existing is not None and "lexicon_counts" in existing:
                self.reused_existing_web = True
                return
            self.web_port = find_free_port(self.web_port + 1, self.host)

        # Reuse an existing local Showdown server on showdown_port if present; otherwise auto-start one
        self.reused_existing_sd = is_port_open(self.host, self.showdown_port, timeout=0.25)

        app = create_app(
            showdown_port=self.showdown_port,
            auto_start_showdown=not self.reused_existing_sd,
            checkpoint_path=self.checkpoint,
            device=self.device,
        )
        config = uvicorn.Config(
            app=app,
            host=self.host,
            port=self.web_port,
            log_config=None,
            log_level="warning",
            access_log=False,
        )
        self._uvicorn_server = uvicorn.Server(config)
        # Prevent uvicorn from installing signal handlers inside a worker thread
        self._uvicorn_server.install_signal_handlers = lambda: None  # type: ignore[method-assign]

        def _serve() -> None:
            try:
                assert self._uvicorn_server is not None
                self._uvicorn_server.run()
            except Exception as exc:
                self.error = str(exc)

        self._thread = threading.Thread(target=_serve, name="vgc-workbench-server", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._uvicorn_server is not None:
            self._uvicorn_server.should_exit = True
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=8.0)


def run_gui_launcher(runner: ManagedWorkbenchRunner) -> None:
    import tkinter as tk
    from tkinter import messagebox

    root = tk.Tk()
    root.title("Gen 9 VGC RL 对战助手 — 桌面控制中心")
    root.geometry("580x500")
    root.minsize(560, 490)
    root.resizable(True, True)
    root.configure(bg="#0F172A")

    # Fonts & Styles
    font_title = ("Microsoft YaHei", 13, "bold")
    font_body = ("Microsoft YaHei", 9)
    font_bold = ("Microsoft YaHei", 9, "bold")
    font_log = ("Consolas", 8)

    # Header
    hdr = tk.Frame(root, bg="#1E293B", padx=16, pady=12)
    hdr.pack(fill="x")
    tk.Label(hdr, text="⚡ Gen 9 VGC RL 实时分析与配队模拟工作台", font=font_title, fg="#38BDF8", bg="#1E293B").pack(anchor="w")
    tk.Label(hdr, text="一键启动本地 Showdown 对战引擎 + 实时 AI 副驾 + 手动可视化配队", font=font_body, fg="#94A3B8", bg="#1E293B").pack(anchor="w", pady=(2, 0))

    # Status Card
    st_frame = tk.Frame(root, bg="#111827", highlightbackground="#334155", highlightthickness=1, padx=14, pady=10)
    st_frame.pack(fill="x", padx=16, pady=(12, 8))

    lbl_sd = tk.Label(st_frame, text="● 本地 Showdown 引擎: 正在启动...", font=font_bold, fg="#FBBF24", bg="#111827", anchor="w")
    lbl_sd.pack(fill="x", pady=2)
    lbl_web = tk.Label(st_frame, text=f"● VGC 实时工作台服务: 启动中 ({runner.url})...", font=font_bold, fg="#FBBF24", bg="#111827", anchor="w")
    lbl_web.pack(fill="x", pady=2)
    lbl_dev = tk.Label(st_frame, text="● 推理设备与模型权重: 检测中...", font=font_body, fg="#CBD5E1", bg="#111827", anchor="w")
    lbl_dev.pack(fill="x", pady=2)

    # Log Box
    log_box = tk.Text(root, height=6, bg="#020617", fg="#94A3B8", font=font_log, bd=0, padx=8, pady=6, state="disabled")
    log_box.pack(fill="x", padx=16, pady=(2, 10))

    def append_log(msg: str) -> None:
        def _do() -> None:
            log_box.configure(state="normal")
            log_box.insert("end", f"[{time.strftime('%H:%M:%S')}] {msg}\n")
            log_box.see("end")
            log_box.configure(state="disabled")

        root.after(0, _do)

    # Action Buttons Grid
    btn_frame = tk.Frame(root, bg="#0F172A")
    btn_frame.pack(fill="x", padx=16, pady=(0, 8))
    btn_frame.columnconfigure(0, weight=1)
    btn_frame.columnconfigure(1, weight=1)

    def on_open_app() -> None:
        mode = open_app_window(runner.url, prefer_app_mode=True)
        append_log(f"已打开独立工作台窗口 ({mode}) -> {runner.url}")

    def on_open_browser() -> None:
        webbrowser.open(runner.url)
        append_log(f"已在默认浏览器打开 -> {runner.url}")

    def on_open_reports() -> None:
        rep_dir = PROJECT_ROOT / "outputs" / "reports"
        rep_dir.mkdir(parents=True, exist_ok=True)
        os.startfile(str(rep_dir))
        append_log(f"已打开复盘报告目录 -> {rep_dir}")

    def on_copy_userscript() -> None:
        script_url = f"{runner.url}/tools/showdown_live_advisor.user.js"
        root.clipboard_clear()
        root.clipboard_append(script_url)
        webbrowser.open(script_url)
        append_log(f"已复制并打开悬浮插件链接: {script_url}")

    def on_open_playshowdown() -> None:
        for exe in PLAYSHOWDOWN_DESKTOP_CANDIDATES:
            if exe.exists():
                subprocess.Popen([str(exe)], cwd=str(exe.parent))
                append_log(f"已启动本地 PlayShowdown 桌面端 -> {exe}")
                return
        webbrowser.open("https://play.pokemonshowdown.com/")
        append_log("未检测到本地桌面端，已在浏览器打开 play.pokemonshowdown.com")

    btn_open_app = tk.Button(
        btn_frame,
        text="🚀 打开 VGC 独立工作台窗口",
        font=font_bold,
        bg="#2563EB",
        fg="#FFFFFF",
        disabledforeground="#CBD5E1",
        activebackground="#1D4ED8",
        activeforeground="#FFFFFF",
        bd=0,
        pady=8,
        cursor="hand2",
        state="disabled",
        command=on_open_app,
    )
    btn_open_app.grid(row=0, column=0, sticky="ew", padx=(0, 5), pady=4)

    btn_browser = tk.Button(
        btn_frame,
        text="🌐 在默认浏览器打开",
        font=font_body,
        bg="#1E293B",
        fg="#F8FAFC",
        activebackground="#334155",
        activeforeground="#FFFFFF",
        bd=0,
        pady=8,
        cursor="hand2",
        state="disabled",
        command=on_open_browser,
    )
    btn_browser.grid(row=0, column=1, sticky="ew", padx=(5, 0), pady=4)

    btn_reports = tk.Button(
        btn_frame,
        text="📂 打开 PDF/PNG 复盘报告目录",
        font=font_body,
        bg="#1E293B",
        fg="#F8FAFC",
        activebackground="#334155",
        activeforeground="#FFFFFF",
        bd=0,
        pady=7,
        cursor="hand2",
        command=on_open_reports,
    )
    btn_reports.grid(row=1, column=0, sticky="ew", padx=(0, 5), pady=4)

    btn_script = tk.Button(
        btn_frame,
        text="📡 获取 PlayShowdown 悬浮插件",
        font=font_body,
        bg="#1E293B",
        fg="#F8FAFC",
        activebackground="#334155",
        activeforeground="#FFFFFF",
        bd=0,
        pady=7,
        cursor="hand2",
        state="disabled",
        command=on_copy_userscript,
    )
    btn_script.grid(row=1, column=1, sticky="ew", padx=(5, 0), pady=4)

    btn_ps = tk.Button(
        btn_frame,
        text="🎮 启动 PlayShowdown 游戏端",
        font=font_body,
        bg="#0F766E",
        fg="#FFFFFF",
        activebackground="#115E59",
        activeforeground="#FFFFFF",
        bd=0,
        pady=7,
        cursor="hand2",
        command=on_open_playshowdown,
    )
    btn_ps.grid(row=2, column=0, sticky="ew", padx=(0, 5), pady=4)

    closing = {"flag": False}

    def on_shutdown() -> None:
        if closing["flag"]:
            return
        closing["flag"] = True
        append_log("正在安全关闭本地 Showdown 与工作台服务...")
        lbl_web.configure(text="● 正在停止后台服务，请稍候...", fg="#FBBF24")
        root.update_idletasks()
        try:
            runner.stop()
        finally:
            root.destroy()

    btn_quit = tk.Button(
        btn_frame,
        text="⏹ 安全停止全部服务并退出",
        font=font_bold,
        bg="#DC2626",
        fg="#FFFFFF",
        activebackground="#B91C1C",
        activeforeground="#FFFFFF",
        bd=0,
        pady=7,
        cursor="hand2",
        command=on_shutdown,
    )
    btn_quit.grid(row=2, column=1, sticky="ew", padx=(5, 0), pady=4)

    root.protocol("WM_DELETE_WINDOW", on_shutdown)

    # Background startup monitor thread
    def _boot() -> None:
        append_log("正在初始化本地 Pokemon Showdown 引擎与 FastAPI 工作台...")
        try:
            runner.start()
        except Exception as exc:
            append_log(f"启动异常: {exc}")
            root.after(0, lambda: messagebox.showerror("启动失败", str(exc)))
            return

        status = wait_for_workbench_ready(runner.url, timeout=40.0)
        if status is None:
            err_msg = runner.error or "服务启动超时，请检查 Node.js 与端口占用。"
            append_log(f"启动失败: {err_msg}")
            root.after(0, lambda: lbl_web.configure(text="● 工作台启动失败", fg="#EF4444"))
            return

        sd_ok = status.get("showdown_online", False)
        dev_str = str(status.get("device", "cpu")).upper()
        ckpt_path = status.get("checkpoint")
        ckpt_name = Path(ckpt_path).name if ckpt_path else "初始权重 (未训练)"

        def _on_ready() -> None:
            lbl_sd.configure(
                text=f"● 本地 Showdown 引擎: {'运行中' if sd_ok else '离线'} (127.0.0.1:{status.get('showdown_port')})",
                fg="#22C55E" if sd_ok else "#FBBF24",
            )
            lbl_web.configure(
                text=f"● VGC 实时工作台服务: 运行中 ({runner.url})",
                fg="#22C55E",
            )
            lbl_dev.configure(text=f"● 计算设备: {dev_str}  |  策略模型: {ckpt_name}")
            btn_open_app.configure(state="normal")
            btn_browser.configure(state="normal")
            btn_script.configure(state="normal")
            mode = open_app_window(runner.url, prefer_app_mode=True)
            append_log(f"全部服务就绪！已自动打开工作台 ({mode})")

        root.after(0, _on_ready)

    threading.Thread(target=_boot, name="vgc-boot-thread", daemon=True).start()
    root.mainloop()


def run_console_launcher(runner: ManagedWorkbenchRunner, *, open_window: bool = True) -> None:
    print("=== Gen 9 VGC RL 一键启动器 (Console Mode) ===")
    runner.start()
    status = wait_for_workbench_ready(runner.url, timeout=40.0)
    if status is None:
        print(f"[ERROR] Workbench failed to start: {runner.error}")
        runner.stop()
        sys.exit(1)

    print(f"  [OK] Workbench URL : {runner.url}")
    print(f"  [OK] Showdown Port : {status.get('showdown_port')} (online={status.get('showdown_online')})")
    print(f"  [OK] Device        : {status.get('device')} | Checkpoint: {status.get('checkpoint')}")
    if open_window:
        mode = open_app_window(runner.url, prefer_app_mode=True)
        print(f"  [OK] Opened Window : {mode}")
    print("\n按 Ctrl+C 安全停止所有本地服务并退出...")
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n正在安全停止本地 Showdown 与工作台服务...")
    finally:
        runner.stop()
        print("已安全退出。")


def main() -> None:
    parser = argparse.ArgumentParser(description="One-click Desktop Launcher for Gen 9 VGC RL Workbench.")
    parser.add_argument("--port", type=int, default=8080, help="Preferred Workbench web port")
    parser.add_argument("--showdown-port", type=int, default=8000, help="Preferred local Showdown port")
    parser.add_argument("--checkpoint", default=None, help="Optional RL checkpoint (.pt)")
    parser.add_argument("--device", default="auto", help="auto | cuda | cpu")
    parser.add_argument("--no-gui", action="store_true", help="Run in console mode without Tkinter control window")
    parser.add_argument("--check-only", action="store_true", help="Start services, verify HTTP 200 health, and stop cleanly")
    args = parser.parse_args()

    runner = ManagedWorkbenchRunner(
        web_port=args.port,
        showdown_port=args.showdown_port,
        checkpoint=args.checkpoint,
        device=args.device,
    )

    if args.check_only:
        runner.start()
        try:
            st = wait_for_workbench_ready(runner.url, timeout=35.0)
            if st is None:
                raise RuntimeError(f"Health check failed: {runner.error}")
            with urllib.request.urlopen(runner.url, timeout=5.0) as resp:
                assert resp.status == 200
            print(f"CHECK OK: url={runner.url} showdown_online={st.get('showdown_online')} device={st.get('device')}")
        finally:
            runner.stop()
        return

    if args.no_gui:
        run_console_launcher(runner, open_window=True)
    else:
        run_gui_launcher(runner)


if __name__ == "__main__":
    main()

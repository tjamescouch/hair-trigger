"""Pure-Pixel Embodied Gymnasium Bridge for Hair Trigger (`hair_trigger_gym.py`).

Zero text prompts, zero coordinate leaks, zero duplicate rulebooks:
- Authoritative physics & rules remain in the single JS rulebook + 3D WebGL/WebGPU renderer (`files/web/`).
- Observations are strictly raw rendered first-person RGB pixel frames (`uint8 [H, W, 3]`) from the
  commander's 1.6 m eye camera or FPV recon drone camera, including the physical barrel sight ray.
- Actions are a 9-float continuous embodied motor vector (`float32[9]`):
    `[move_fwd, move_strafe, look_dyaw, look_dpitch, view_select, aim_daz, aim_del, aim_dpower, action_slot]`
- Zero mandatory dependencies beyond `numpy` (subclasses `gymnasium.Env` automatically when `gymnasium` is installed).
"""

from __future__ import annotations

import base64
from functools import partial
import hashlib
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import socket
import struct
import subprocess
import threading
from typing import Any, Dict, Optional, Tuple

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces

    _EnvBase = gym.Env
except ImportError:  # Zero-dependency fallback when gymnasium is not installed

    class _EnvBase:  # type: ignore[no-redef]
        metadata: Dict[str, Any] = {}

    spaces = None  # type: ignore[assignment]


ACTION_SLOTS: Tuple[str, ...] = (
    "hold",
    "fire",
    "salvo",
    "abm_defense",
    "build_reactor",
    "build_wind",
    "build_silo",
    "pump_water",
    "craft_ammo",
    "rocket_barrage",
    "drone_strike",
    "train_troops",
    "build_laser",
    "build_drones",
    "cut_water",
    "launch_decoys",
    "snipe",
)


def _find_chrome_binary() -> Optional[str]:
    candidates = [
        os.environ.get("CHROME_BIN", ""),
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Chromium.app/Contents/MacOS/Chromium",
        shutil.which("google-chrome") or "",
        shutil.which("google-chrome-stable") or "",
        shutil.which("chromium") or "",
        shutil.which("chromium-browser") or "",
    ]
    for c in candidates:
        if c and Path(c).is_file():
            return c
    return None


def _ws_accept_handshake(conn: socket.socket) -> None:
    req = b""
    while b"\r\n\r\n" not in req:
        chunk = conn.recv(4096)
        if not chunk:
            raise ConnectionError("EOF during WebSocket HTTP upgrade")
        req += chunk
    key = ""
    for line in req.decode("utf-8", errors="replace").split("\r\n"):
        if line.lower().startswith("sec-websocket-key:"):
            key = line.split(":", 1)[1].strip()
            break
    if not key:
        raise ValueError("Missing Sec-WebSocket-Key header")
    accept = base64.b64encode(
        hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode("ascii")).digest()
    ).decode("ascii")
    resp = (
        "HTTP/1.1 101 Switching Protocols\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
    )
    conn.sendall(resp.encode("ascii"))


def _recv_exact(conn: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("WebSocket closed unexpectedly")
        buf.extend(chunk)
    return bytes(buf)


def _ws_recv_frame(conn: socket.socket) -> Tuple[int, bytes]:
    while True:
        b0, b1 = _recv_exact(conn, 2)
        opcode = b0 & 0x0F
        masked = (b1 & 0x80) != 0
        length = b1 & 0x7F
        if length == 126:
            (length,) = struct.unpack(">H", _recv_exact(conn, 2))
        elif length == 127:
            (length,) = struct.unpack(">Q", _recv_exact(conn, 8))
        mask_key = _recv_exact(conn, 4) if masked else b""
        payload = bytearray(_recv_exact(conn, length)) if length > 0 else bytearray()
        if masked:
            for i in range(length):
                payload[i] ^= mask_key[i & 3]
        if opcode == 0x9:  # Ping -> Pong
            _ws_send_frame(conn, bytes(payload), opcode=0xA)
            continue
        if opcode == 0x8:  # Close
            raise ConnectionError("Browser closed WebSocket session")
        return opcode, bytes(payload)


def _ws_send_frame(conn: socket.socket, data: bytes, *, opcode: int = 0x1) -> None:
    hdr = bytearray([0x80 | (opcode & 0x0F)])
    n = len(data)
    if n < 126:
        hdr.append(n)
    elif n <= 0xFFFF:
        hdr.append(126)
        hdr.extend(struct.pack(">H", n))
    else:
        hdr.append(127)
        hdr.extend(struct.pack(">Q", n))
    conn.sendall(bytes(hdr) + data)


class _QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        pass


class HairTriggerPixelEnv(_EnvBase):
    """Embodied pure-pixel `gymnasium.Env` backed by Hair Trigger's authoritative 3D browser engine."""

    metadata = {"render_modes": ["rgb_array"]}

    def __init__(
        self,
        *,
        obs_size: Tuple[int, int] = (128, 128),
        side: str = "west",
        opponent: str = "reference",
        realtime: bool = True,
        max_steps: int = 400,
        dt: float = 0.25,
        headless: bool = True,
        launch_browser: bool = True,
        base_url: Optional[str] = None,
        ws_port: int = 0,
        connect_timeout: float = 45.0,
    ) -> None:
        super().__init__()
        self.obs_h, self.obs_w = int(obs_size[0]), int(obs_size[1])
        self.side = "east" if side == "east" else "west"
        self.opponent = opponent  # "reference" | "model" | "none"
        self.realtime = bool(realtime)
        self.max_steps = int(max_steps)
        self.dt = float(dt)
        self.headless = bool(headless)
        self.launch_browser = bool(launch_browser)
        self.connect_timeout = float(connect_timeout)
        self._last_obs: Optional[np.ndarray] = None

        if spaces is not None:
            self.observation_space = spaces.Box(
                low=0, high=255, shape=(self.obs_h, self.obs_w, 3), dtype=np.uint8
            )
            low = np.array([-1, -1, -1, -1, -1, -1, -1, -1, 0], dtype=np.float32)
            high = np.array([1, 1, 1, 1, 1, 1, 1, 1, len(ACTION_SLOTS) - 1], dtype=np.float32)
            self.action_space = spaces.Box(low=low, high=high, dtype=np.float32)

        self._srv_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._srv_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._srv_sock.bind(("127.0.0.1", int(ws_port)))
        self._srv_sock.listen(1)
        self.ws_port = int(self._srv_sock.getsockname()[1])
        self.ws_url = f"ws://127.0.0.1:{self.ws_port}"

        self._http_server: Optional[ThreadingHTTPServer] = None
        self._http_thread: Optional[threading.Thread] = None
        if base_url is None:
            web_dir = Path(__file__).resolve().parents[2] / "files" / "web"
            if not (web_dir / "index.html").is_file():
                raise FileNotFoundError(f"Built web bundle missing at {web_dir}; run `npm run build:web` in src/")
            handler = partial(_QuietHandler, directory=str(web_dir))
            self._http_server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
            http_port = self._http_server.server_address[1]
            self._http_thread = threading.Thread(target=self._http_server.serve_forever, daemon=True)
            self._http_thread.start()
            base_url = f"http://127.0.0.1:{http_port}/index.html"

        model_q = "smolvlm" if self.opponent == "model" else "tiny"
        sep = "&" if "?" in base_url else "?"
        self.page_url = f"{base_url}{sep}model={model_q}&gym_ws={self.ws_url}"

        self._browser_proc: Optional[subprocess.Popen[bytes]] = None
        self._conn: Optional[socket.socket] = None
        if self.launch_browser:
            self._spawn_browser()

    def _spawn_browser(self) -> None:
        chrome = _find_chrome_binary()
        if not chrome:
            raise RuntimeError(
                f"Chrome/Chromium not found; open {self.page_url} manually and pass launch_browser=False"
            )
        cmd = [
            chrome,
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-background-timer-throttling",
            "--disable-renderer-backgrounding",
            "--mute-audio",
            "--window-size=960,720",
        ]
        if self.headless:
            cmd.extend(["--headless=new", "--enable-webgl", "--ignore-gpu-blocklist", "--use-gl=angle"])
        cmd.append(self.page_url)
        self._browser_proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def _ensure_connected(self) -> socket.socket:
        if self._conn is not None:
            return self._conn
        self._srv_sock.settimeout(self.connect_timeout)
        conn, _ = self._srv_sock.accept()
        conn.settimeout(self.connect_timeout)
        _ws_accept_handshake(conn)
        op, payload = _ws_recv_frame(conn)
        if op != 0x1 or not json.loads(payload.decode("utf-8")).get("ready"):
            raise RuntimeError("Unexpected WebSocket greeting from Hair Trigger tab")
        self._conn = conn
        return conn

    def _unpack_obs(self, raw: bytes) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        if len(raw) < 24:
            raise ValueError(f"Truncated observation packet ({len(raw)} bytes)")
        reward, term_f, trunc_f, rnd_f, h_f, w_f = struct.unpack("<6f", raw[:24])
        h, w = int(round(h_f)), int(round(w_f))
        expected = 24 + h * w * 3
        if len(raw) != expected:
            raise ValueError(f"Expected {expected} bytes for ({h}, {w}, 3) frame, got {len(raw)}")
        frame = np.frombuffer(raw, dtype=np.uint8, offset=24).reshape((h, w, 3)).copy()
        self._last_obs = frame
        return frame, float(reward), bool(term_f >= 0.5), bool(trunc_f >= 0.5), {"round": int(round(rnd_f))}

    def reset(
        self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        del seed, options
        conn = self._ensure_connected()
        cmd = {
            "type": "reset",
            "obs_h": self.obs_h,
            "obs_w": self.obs_w,
            "side": self.side,
            "opponent": self.opponent,
            "realtime": self.realtime,
            "max_steps": self.max_steps,
        }
        _ws_send_frame(conn, json.dumps(cmd).encode("utf-8"), opcode=0x1)
        op, raw = _ws_recv_frame(conn)
        if op == 0x1:
            raise RuntimeError(f"Browser error on reset: {raw.decode('utf-8', errors='replace')}")
        if op != 0x2:
            raise RuntimeError(f"Expected binary frame from browser reset, got opcode {op}")
        obs, _, _, _, info = self._unpack_obs(raw)
        return obs, info

    def step(self, action: Any) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        conn = self._ensure_connected()
        vec = np.asarray(action, dtype=np.float32).reshape(-1)
        if vec.size != 9:
            raise ValueError(f"Expected 9-element embodied motor vector, got shape {vec.shape}")
        cmd = {"type": "step", "action": [float(x) for x in vec], "dt": self.dt}
        _ws_send_frame(conn, json.dumps(cmd).encode("utf-8"), opcode=0x1)
        op, raw = _ws_recv_frame(conn)
        if op == 0x1:
            raise RuntimeError(f"Browser error on step: {raw.decode('utf-8', errors='replace')}")
        if op != 0x2:
            raise RuntimeError(f"Expected binary frame from browser step, got opcode {op}")
        return self._unpack_obs(raw)

    def render(self) -> Optional[np.ndarray]:
        return None if self._last_obs is None else self._last_obs.copy()

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except OSError:
                pass
            self._conn = None
        try:
            self._srv_sock.close()
        except OSError:
            pass
        if self._browser_proc is not None:
            try:
                self._browser_proc.terminate()
                self._browser_proc.wait(timeout=4)
            except Exception:
                try:
                    self._browser_proc.kill()
                except Exception:
                    pass
            self._browser_proc = None
        if self._http_server is not None:
            try:
                self._http_server.shutdown()
                self._http_server.server_close()
            except Exception:
                pass
            self._http_server = None

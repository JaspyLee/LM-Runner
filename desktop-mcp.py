"""Desktop control for the local agent (MCP server): lets the model see the screen and use the mouse and keyboard.

Tools: screenshot, zoom, click, move, drag, scroll, type_text, press, wait, list_windows, focus_window.

Coordinates: every tool uses the pixel coordinates of the picture that `screenshot` returns (the screen scaled
down to at most 1280 px wide), not the real screen resolution. This server converts them.

Safety:
  * STOP SIGNAL: push the real mouse pointer into the top-left corner of the screen. Every action is refused
    from then on until this server is restarted (start a new agent session).
  * At most MAX_ACTIONS actions per session.
  * It runs without administrator rights, so Windows does not let it click or type into elevated windows
    (UAC prompts, admin consoles, Task Manager).
  * Every action is written to logs\\desktop-actions.log (typed text is logged by length only).
  * In opencode the action tools are set to ask for approval (see opencode.json, "desktop_*").
Uses only the Python standard library plus the MCP package: no screenshot or automation library is needed.
"""
import ctypes
import ctypes.wintypes as wt
import datetime
import struct
import time
import zlib
from pathlib import Path

from mcp.server.mcpserver import Image, MCPServer

MAX_W = 1280            # width of the picture the model sees
MAX_ACTIONS = 300
LOG = Path(__file__).with_name("logs") / "desktop-actions.log"

try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)      # real pixels, whatever the display scaling
except Exception:
    pass
user32 = ctypes.WinDLL("user32", use_last_error=True)
gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
H = ctypes.c_void_p
user32.GetDC.restype = H; user32.GetDC.argtypes = [H]
user32.ReleaseDC.argtypes = [H, H]
gdi32.CreateCompatibleDC.restype = H; gdi32.CreateCompatibleDC.argtypes = [H]
gdi32.CreateCompatibleBitmap.restype = H; gdi32.CreateCompatibleBitmap.argtypes = [H, ctypes.c_int, ctypes.c_int]
gdi32.SelectObject.restype = H; gdi32.SelectObject.argtypes = [H, H]
gdi32.SetStretchBltMode.argtypes = [H, ctypes.c_int]
gdi32.StretchBlt.argtypes = [H] + [ctypes.c_int] * 4 + [H] + [ctypes.c_int] * 4 + [wt.DWORD]
gdi32.GetDIBits.argtypes = [H, H, wt.UINT, wt.UINT, ctypes.c_void_p, ctypes.c_void_p, wt.UINT]
gdi32.DeleteObject.argtypes = [H]; gdi32.DeleteDC.argtypes = [H]
user32.GetForegroundWindow.restype = H
user32.GetWindowTextW.argtypes = [H, wt.LPWSTR, ctypes.c_int]
user32.GetWindowTextLengthW.argtypes = [H]
user32.IsWindowVisible.argtypes = [H]
user32.SetForegroundWindow.argtypes = [H]
user32.ShowWindow.argtypes = [H, ctypes.c_int]
user32.IsIconic.argtypes = [H]

mcp = MCPServer("desktop", instructions=(
    "See and control the Windows desktop. Always call screenshot first and work from what it shows. Coordinates are "
    "pixels in the screenshot image. After an action you get a new screenshot: check that it did what you expected "
    "before the next step. The screenshot is scaled down, so small text is easy to misread (an 8 for a 9): before you "
    "rely on, copy or report any number, code or small text, read it with zoom. If a tool says it was stopped, stop "
    "and tell the user."))

state = {"stopped": False, "actions": 0}


# ---------------------------------------------------------------- screen
def screen_size() -> tuple[int, int]:
    return user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)


def factor() -> float:
    """Real pixels per screenshot pixel."""
    return max(1.0, screen_size()[0] / MAX_W)


def shot_size() -> tuple[int, int]:
    w, h = screen_size()
    k = factor()
    return round(w / k), round(h / k)


def to_real(x: float, y: float) -> tuple[int, int]:
    w, h = screen_size()
    k = factor()
    return max(0, min(w - 1, round(x * k))), max(0, min(h - 1, round(y * k)))


def cursor() -> tuple[int, int]:
    p = wt.POINT()
    user32.GetCursorPos(ctypes.byref(p))
    return p.x, p.y


def png(rgb_rows: list[bytes], w: int, h: int) -> bytes:
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    raw = b"".join(b"\x00" + r for r in rgb_rows)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")


def grab(sx: int, sy: int, sw: int, sh: int, ow: int, oh: int) -> bytes:
    """Copy a rectangle of the real screen, scaled to ow x oh, as PNG bytes."""
    hdc = user32.GetDC(None)
    mem = gdi32.CreateCompatibleDC(hdc)
    bmp = gdi32.CreateCompatibleBitmap(hdc, ow, oh)
    old = gdi32.SelectObject(mem, bmp)
    try:
        gdi32.SetStretchBltMode(mem, 4)                                          # HALFTONE: smooth downscale
        gdi32.StretchBlt(mem, 0, 0, ow, oh, hdc, sx, sy, sw, sh, 0x00CC0020)     # SRCCOPY
        header = struct.pack("<IiiHHIIiiII", 40, ow, -oh, 1, 32, 0, 0, 0, 0, 0, 0)  # top-down 32-bit
        buf = ctypes.create_string_buffer(ow * oh * 4)
        gdi32.SelectObject(mem, old)
        gdi32.GetDIBits(mem, bmp, 0, oh, buf, header, 0)
    finally:
        gdi32.DeleteObject(bmp); gdi32.DeleteDC(mem); user32.ReleaseDC(None, hdc)
    data, rows, stride = buf.raw, [], ow * 4
    for y in range(oh):
        row = data[y * stride:(y + 1) * stride]
        rgb = bytearray(ow * 3)
        rgb[0::3], rgb[1::3], rgb[2::3] = row[2::4], row[1::4], row[0::4]         # BGRA -> RGB
        rows.append(bytes(rgb))
    return png(rows, ow, oh)


def window_title(hwnd) -> str:
    n = user32.GetWindowTextLengthW(hwnd)
    if n <= 0:
        return ""
    buf = ctypes.create_unicode_buffer(n + 1)
    user32.GetWindowTextW(hwnd, buf, n + 1)
    return buf.value


def view(note: str = "") -> list:
    w, h = screen_size()
    ow, oh = shot_size()
    cx, cy = cursor()
    k = factor()
    text = (f"{note + ' ' if note else ''}Screenshot {ow}x{oh} px. Pointer at ({round(cx / k)}, {round(cy / k)}). "
            f"Active window: {window_title(user32.GetForegroundWindow()) or '(none)'}.")
    return [text, Image(data=grab(0, 0, w, h, ow, oh), format="png")]


# ---------------------------------------------------------------- input
ULONG_PTR = ctypes.c_size_t


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [("dx", wt.LONG), ("dy", wt.LONG), ("mouseData", wt.DWORD), ("dwFlags", wt.DWORD), ("time", wt.DWORD), ("dwExtraInfo", ULONG_PTR)]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [("wVk", wt.WORD), ("wScan", wt.WORD), ("dwFlags", wt.DWORD), ("time", wt.DWORD), ("dwExtraInfo", ULONG_PTR)]


class _U(ctypes.Union):
    _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT)]


class INPUT(ctypes.Structure):
    _fields_ = [("type", wt.DWORD), ("u", _U)]


user32.SendInput.argtypes = [wt.UINT, ctypes.POINTER(INPUT), ctypes.c_int]


def send(*inputs: INPUT) -> None:
    arr = (INPUT * len(inputs))(*inputs)
    user32.SendInput(len(inputs), arr, ctypes.sizeof(INPUT))


def mouse(flags: int, data: int = 0) -> INPUT:
    return INPUT(type=0, u=_U(mi=MOUSEINPUT(0, 0, data & 0xFFFFFFFF, flags, 0, 0)))


def key(vk: int = 0, up: bool = False, char: int | None = None) -> INPUT:
    if char is not None:                                                # a UTF-16 unit, whatever the keyboard layout
        return INPUT(type=1, u=_U(ki=KEYBDINPUT(0, char, 0x0004 | (0x0002 if up else 0), 0, 0)))
    ext = 0x0001 if vk in EXTENDED else 0
    return INPUT(type=1, u=_U(ki=KEYBDINPUT(vk, 0, ext | (0x0002 if up else 0), 0, 0)))


BUTTONS = {"left": (0x0002, 0x0004), "right": (0x0008, 0x0010), "middle": (0x0020, 0x0040)}
VK = {"ctrl": 0x11, "control": 0x11, "shift": 0x10, "alt": 0x12, "win": 0x5B, "windows": 0x5B, "cmd": 0x5B,
      "enter": 0x0D, "return": 0x0D, "tab": 0x09, "esc": 0x1B, "escape": 0x1B, "space": 0x20, "backspace": 0x08,
      "delete": 0x2E, "del": 0x2E, "insert": 0x2D, "home": 0x24, "end": 0x23, "pageup": 0x21, "pagedown": 0x22,
      "up": 0x26, "down": 0x28, "left": 0x25, "right": 0x27, "printscreen": 0x2C, "capslock": 0x14, "menu": 0x5D,
      **{f"f{i}": 0x6F + i for i in range(1, 13)}}
EXTENDED = {0x2E, 0x2D, 0x24, 0x23, 0x21, 0x22, 0x26, 0x28, 0x25, 0x27, 0x5B, 0x5D}


def guard(what: str) -> str | None:
    """Refusal text if the action must not run, else None (and the action is counted and logged)."""
    if state["stopped"]:
        return "Stopped: the user gave the stop signal earlier. No further desktop actions are allowed in this session. Tell the user."
    cx, cy = cursor()
    if cx <= 3 and cy <= 3:
        state["stopped"] = True
        log("STOP signal (pointer in the top-left corner)")
        return "Stopped: the pointer is in the top-left corner of the screen, which is the user's stop signal. Do nothing more on the desktop and tell the user."
    if state["actions"] >= MAX_ACTIONS:
        return f"Stopped: the limit of {MAX_ACTIONS} desktop actions for one session was reached. Tell the user."
    state["actions"] += 1
    log(what)
    return None


def log(what: str) -> None:
    try:
        LOG.parent.mkdir(exist_ok=True)
        with LOG.open("a", encoding="utf-8") as f:
            f.write(f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} {what}\n")
    except OSError:
        pass


def after(note: str, pause: float = 0.7) -> list:
    time.sleep(pause)
    return view(note)


# ---------------------------------------------------------------- tools
@mcp.tool()
def screenshot() -> list:
    """Look at the screen. Returns a picture of the whole desktop; all coordinates refer to this picture."""
    return view()


@mcp.tool()
def zoom(x: int, y: int, width: int = 400, height: int = 250) -> list:
    """Look closely at part of the screen (to read small text): the area of the screenshot centred on (x, y),
    width x height screenshot pixels, shown at full detail. Coordinates for other tools do not change."""
    ow, oh = shot_size()
    width, height = max(40, min(int(width), ow)), max(40, min(int(height), oh))
    left, top = max(0, min(ow - width, int(x) - width // 2)), max(0, min(oh - height, int(y) - height // 2))
    k = factor()
    sw, sh = round(width * k), round(height * k)
    scale = min(1.0, 1600 / sw)
    data = grab(round(left * k), round(top * k), sw, sh, round(sw * scale), round(sh * scale))
    return [f"Enlarged view of the screenshot area from ({left}, {top}) to ({left + width}, {top + height}).", Image(data=data, format="png")]


@mcp.tool()
def click(x: int, y: int, button: str = "left", count: int = 1) -> list:
    """Click at (x, y) in screenshot pixels. button: left, right or middle. count: 2 for a double-click."""
    if button not in BUTTONS:
        return ["button must be left, right or middle."]
    count = max(1, min(int(count), 3))
    if (no := guard(f"click {button} x{count} at ({x},{y})")):
        return [no]
    user32.SetCursorPos(*to_real(x, y))
    time.sleep(0.08)
    down, up = BUTTONS[button]
    for _ in range(count):
        send(mouse(down), mouse(up))
        time.sleep(0.06)
    return after(f"Clicked {button}{' twice' if count == 2 else ''} at ({x}, {y}).")


@mcp.tool()
def move(x: int, y: int) -> list:
    """Move the pointer to (x, y) without clicking (for hover menus and tooltips)."""
    if (no := guard(f"move to ({x},{y})")):
        return [no]
    user32.SetCursorPos(*to_real(x, y))
    return after(f"Pointer moved to ({x}, {y}).", 0.5)


@mcp.tool()
def drag(x1: int, y1: int, x2: int, y2: int) -> list:
    """Press the left button at (x1, y1), move to (x2, y2) and release."""
    if (no := guard(f"drag ({x1},{y1}) -> ({x2},{y2})")):
        return [no]
    ax, ay = to_real(x1, y1)
    bx, by = to_real(x2, y2)
    user32.SetCursorPos(ax, ay)
    time.sleep(0.1)
    send(mouse(0x0002))
    for i in range(1, 13):
        user32.SetCursorPos(round(ax + (bx - ax) * i / 12), round(ay + (by - ay) * i / 12))
        time.sleep(0.02)
    send(mouse(0x0004))
    return after(f"Dragged from ({x1}, {y1}) to ({x2}, {y2}).")


@mcp.tool()
def scroll(x: int, y: int, amount: int) -> list:
    """Turn the mouse wheel at (x, y). amount: notches, positive scrolls up, negative scrolls down (try 3 to 5)."""
    amount = max(-30, min(int(amount), 30))
    if (no := guard(f"scroll {amount} at ({x},{y})")):
        return [no]
    user32.SetCursorPos(*to_real(x, y))
    time.sleep(0.05)
    send(mouse(0x0800, amount * 120))
    return after(f"Scrolled {'up' if amount > 0 else 'down'} {abs(amount)} at ({x}, {y}).", 0.5)


@mcp.tool()
def type_text(text: str) -> list:
    """Type text at the keyboard focus (click the field first). A newline in the text presses Enter."""
    if len(text) > 4000:
        return ["Too long: type at most 4000 characters at a time."]
    if (no := guard(f"type {len(text)} characters")):
        return [no]
    for ch in text.replace("\r\n", "\n"):
        if ch == "\n":
            send(key(0x0D), key(0x0D, up=True))
        elif ch == "\t":
            send(key(0x09), key(0x09, up=True))
        else:
            raw = ch.encode("utf-16-le")                                # one or two UTF-16 units per character
            for i in range(0, len(raw), 2):
                unit = raw[i] | (raw[i + 1] << 8)
                send(key(char=unit)); time.sleep(0.008)
                send(key(char=unit, up=True))
        time.sleep(0.02)      # typed any faster, Notepad dropped and repeated characters (seen 2026-11-20)
    return after(f"Typed {len(text)} characters.")


@mcp.tool()
def press(keys: str) -> list:
    """Press a key or a combination, for example: enter, esc, tab, ctrl+s, ctrl+shift+t, alt+f4, win, f5, down."""
    parts = [p.strip().lower() for p in keys.replace(" ", "").split("+") if p.strip()]
    codes = []
    for p in parts:
        if p in VK:
            codes.append(VK[p])
        elif len(p) == 1 and (p.isalnum()):
            codes.append(ord(p.upper()))
        else:
            return [f"Unknown key '{p}'. Use names like enter, esc, tab, ctrl, shift, alt, win, f1-f12, up, down, or a single letter or digit."]
    if not codes or len(codes) > 4:
        return ["Give one key or a combination of up to four."]
    if (no := guard(f"press {'+'.join(parts)}")):
        return [no]
    for c in codes:
        send(key(c)); time.sleep(0.02)
    for c in reversed(codes):
        send(key(c, up=True)); time.sleep(0.02)
    return after(f"Pressed {'+'.join(parts)}.")


@mcp.tool()
def wait(seconds: float = 1.0) -> list:
    """Wait (up to 5 seconds) for something to load, then look at the screen again."""
    time.sleep(max(0.1, min(float(seconds), 5.0)))
    return view("Waited.")


def _windows() -> list[tuple[int, str]]:
    found = []

    @ctypes.WINFUNCTYPE(wt.BOOL, H, wt.LPARAM)
    def each(hwnd, _):
        if user32.IsWindowVisible(hwnd):
            t = window_title(hwnd)
            if t and t not in ("Program Manager",):
                found.append((hwnd, t))
        return True
    user32.EnumWindows(each, 0)
    return found


@mcp.tool()
def list_windows() -> str:
    """List the titles of the open windows."""
    return "\n".join(t for _, t in _windows()) or "No windows found."


@mcp.tool()
def focus_window(title_contains: str) -> list:
    """Bring a window to the front. title_contains: part of its title (see list_windows)."""
    want = title_contains.strip().lower()
    match = [(h, t) for h, t in _windows() if want and want in t.lower()]
    if not match:
        return [f"No open window has '{title_contains}' in its title."]
    if (no := guard(f"focus window '{match[0][1][:60]}'")):
        return [no]
    hwnd = match[0][0]
    if user32.IsIconic(hwnd):
        user32.ShowWindow(hwnd, 9)                                     # restore if minimised
    send(key(0x12), key(0x12, up=True))                                # a tap of Alt lets Windows allow the switch
    user32.SetForegroundWindow(hwnd)
    return after(f"Brought '{match[0][1][:80]}' to the front.")


if __name__ == "__main__":
    mcp.run("stdio")

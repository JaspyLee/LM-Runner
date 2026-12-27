"""Shared user-data directory resolver for LM-Runner.

Points JSON outputs, runtime logs, and generated images at separate subfolders
inside the user's Windows Documents folder (resolved via SHGetKnownFolderPath so
OneDrive / localized names like 'OneDrive\\Documentos' are handled accurately):

  <Documents>\\LM-Runner\\JSON\\    -> chats-sync.json, director_history.jsonl, remote_config.json
  <Documents>\\LM-Runner\\Logs\\    -> server.err.log, server.out.log, comfyui.log, search-bridge.log, halobox.*.log
  <Documents>\\LM-Runner\\Images\\  -> generated ComfyUI / FLUX / Krea 2 / 5070 Ti images & _refs
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from uuid import UUID


def get_documents_dir() -> Path:
    """Resolve the active Windows 'Documents' known folder (handles OneDrive & localization)."""
    override = os.environ.get("LM_RUNNER_DOCS_DIR", "").strip()
    if override:
        return Path(override)
    if os.name == "nt":
        try:
            # FOLDERID_Documents = {FDD39AD0-238F-46AF-ADB4-6C85480369C7}
            class _GUID(ctypes.Structure):
                _fields_ = [
                    ("Data1", ctypes.c_uint32),
                    ("Data2", ctypes.c_uint16),
                    ("Data3", ctypes.c_uint16),
                    ("Data4", ctypes.c_ubyte * 8),
                ]

            u = UUID("{FDD39AD0-238F-46AF-ADB4-6C85480369C7}")
            guid = _GUID(u.fields[0], u.fields[1], u.fields[2], (ctypes.c_ubyte * 8)(*u.bytes[8:]))
            ptr = ctypes.c_wchar_p()
            hr = ctypes.windll.shell32.SHGetKnownFolderPath(ctypes.byref(guid), 0, None, ctypes.byref(ptr))
            if hr == 0 and ptr.value:
                path_str = ptr.value
                ctypes.windll.ole32.CoTaskMemFree(ptr)
                p = Path(path_str)
                if p.exists():
                    return p
        except Exception:
            pass
    home = Path.home()
    for cand in (
        home / "OneDrive" / "Documentos",
        home / "OneDrive" / "Documents",
        home / "Documents",
        home / "Documentos",
    ):
        if cand.exists():
            return cand
    return home / "Documents"


DOCS_DIR: Path = get_documents_dir()
RUNNER_DOCS_DIR: Path = DOCS_DIR / "LM-Runner"
JSON_DIR: Path = RUNNER_DOCS_DIR / "JSON"
LOGS_DIR: Path = RUNNER_DOCS_DIR / "Logs"
IMAGES_DIR: Path = RUNNER_DOCS_DIR / "Images"


def ensure_dirs() -> tuple[Path, Path, Path]:
    for d in (JSON_DIR, LOGS_DIR, IMAGES_DIR):
        d.mkdir(parents=True, exist_ok=True)
    return JSON_DIR, LOGS_DIR, IMAGES_DIR


ensure_dirs()

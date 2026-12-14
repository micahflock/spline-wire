"""The system clipboard's text, for Paste from splinelink (splinelink.py), in Fusion on Windows or a Mac.

Fusion's API has no clipboard, so this reads it as each system offers it. FreeCAD (Qt's clipboard)
and Blender (the window manager's) have their own, so this is the Fusion add-in's alone.
Pure Python with no Fusion imports, so it can be unit-tested outside Fusion.
"""
from __future__ import annotations

import subprocess
import sys


def text() -> str:
    """Text on the system clipboard ("" if there is none, or it can't be read)."""
    if sys.platform == "win32":
        return _read_windows()
    if sys.platform == "darwin":
        return _read_mac()
    return ""


def _read_mac() -> str:
    """pbpaste, by its full path (an app's PATH may not hold /usr/bin), as UTF-8 whatever the
    locale an app was started with (under LANG=C pbpaste writes non-ASCII text as "?")."""
    import os

    env = dict(os.environ, LANG="en_US.UTF-8", LC_ALL="en_US.UTF-8")
    try:
        run = subprocess.run(["/usr/bin/pbpaste", "-Prefer", "txt"], capture_output=True,
                             check=False, timeout=5, env=env)
    except (OSError, subprocess.SubprocessError):
        return ""
    return run.stdout.decode("utf-8", errors="replace")


def _read_windows() -> str:
    """CF_UNICODETEXT through the Win32 API. Its own WinDLL handles, so the argument types set here
    don't change ctypes.windll for other add-ins in Fusion's Python; a few tries, as another program
    may hold the clipboard for a moment."""
    import ctypes
    import time
    from ctypes import wintypes

    CF_UNICODETEXT = 13
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    user32.OpenClipboard.argtypes = [wintypes.HWND]
    user32.OpenClipboard.restype = wintypes.BOOL
    user32.GetClipboardData.argtypes = [wintypes.UINT]
    user32.GetClipboardData.restype = wintypes.HANDLE
    user32.CloseClipboard.restype = wintypes.BOOL
    kernel32.GlobalLock.argtypes = [wintypes.HGLOBAL]
    kernel32.GlobalLock.restype = wintypes.LPVOID
    kernel32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
    kernel32.GlobalUnlock.restype = wintypes.BOOL
    for _attempt in range(5):
        if user32.OpenClipboard(None):
            break
        time.sleep(0.05)
    else:
        return ""
    try:
        handle = user32.GetClipboardData(CF_UNICODETEXT)
        if not handle:
            return ""
        ptr = kernel32.GlobalLock(handle)
        if not ptr:
            return ""
        try:
            return ctypes.wstring_at(ptr)
        finally:
            kernel32.GlobalUnlock(handle)
    finally:
        user32.CloseClipboard()

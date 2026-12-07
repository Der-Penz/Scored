import contextlib
import ctypes
import os
import platform
import subprocess
import tkinter as tk
from pathlib import Path

import ttkbootstrap as ttk


def center_dialog(window: tk.Toplevel, parent: tk.Misc) -> None:
    """Center *window* over *parent* on screen."""
    # Inform the Window Manager / Wayland compositor that this is a child dialog
    window.transient(parent)  # type: ignore

    # Set window type hint for XWayland/Linux WMs
    with contextlib.suppress(tk.TclError):
        window.wm_attributes("-type", "dialog")

    window.update_idletasks()
    window_w, window_h = window.winfo_width(), window.winfo_height()

    try:
        x = parent.winfo_rootx()
        y = parent.winfo_rooty()
        parent_w = parent.winfo_width()
        parent_h = parent.winfo_height()
    except tk.TclError:
        x = y = 0
        parent_w = parent_h = 0

    x_pos = x + max(0, (parent_w - window_w) // 2)
    y_pos = y + max(0, (parent_h - window_h) // 2)

    # Geometry positioning (works via XWayland when transient is set)
    window.geometry(f"+{x_pos}+{y_pos}")


def open_in_file_manager(path: Path | str) -> None:
    """Open *path* with the file manager of the current system."""
    target = Path(path)
    system = platform.system()

    if system == "Windows":
        os.startfile(str(target))
        return

    program = "open" if system == "Darwin" else "xdg-open"
    subprocess.run(
        [program, str(target)],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def enable_full_dark_mode_windows(root: ttk.App) -> None:
    """
    Force dark title bar frame directly on the window handle

    Parameters
    ----------
    root : ttk.App
        The root window of the application.
    """
    try:
        # Force Tkinter to fully initialize the window frame manager first
        root.update_idletasks()

        # With ttkbootstrap, the root winfo_id maps directly to the target window handle
        hwnd = ctypes.windll.user32.GetParent(root.winfo_id())  # type: ignore
        if not hwnd:
            hwnd = root.winfo_id()

        # DWMWA_USE_IMMERSIVE_DARK_MODE attribute code
        # 20 is standard for Windows 11 / recent Win 10 builds
        value = ctypes.c_int(1)
        ctypes.windll.dwmapi.DwmSetWindowAttribute(  # type: ignore
            hwnd, 20, ctypes.byref(value), ctypes.sizeof(value)
        )
    except Exception:
        pass

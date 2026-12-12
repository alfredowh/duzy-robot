from __future__ import annotations

import base64
import queue
import threading
import tkinter as tk
from collections.abc import Callable
from tkinter import messagebox, scrolledtext

from cell_api.protocol import MOUNTS, CellError

POLL_S = 0.3
DRAIN_MS = 100
VIEW_MAX = (960, 600)
AROUND = (300, 400)
LOG_LINES = 500
LOG_HEIGHT = 6

GREEN, GREY, RED, BLUE, OFF = "#2e7d32", "#455a64", "#c62828", "#1565c0", "#9e9e9e"
STEPS = (
    ("1. Plan main", RED, "plan_main"),
    ("2. Collect main", RED, "collect_main"),
    ("3. Plan val", RED, "plan_val"),
    ("4. Collect val", RED, "collect_val"),
    ("5. Solve", BLUE, "solve"),
    ("6. Save", GREEN, "save"),
)
SAFETY = (
    "Plan and Collect move the arm: someone at the emergency stop. Live view ON lets the arm go slack: hold it."
)
NO_VIEW = (
    "The camera's view needs numpy and opencv-python (the images extra: the guide's Install).\n"
    "The buttons, the state and the log work without it."
)


def controls(progress: dict | None) -> dict[str, bool]:
    names = ["live_on", "live_off", "mount", *(step for _, _, step in STEPS)]
    if progress is None:
        on = {name: name == "live_off" for name in names}
    else:
        running = bool(progress.get("running"))
        on = {name: not running for name in names}
        on["live_off"] = True
        if running and progress.get("step") == "live":
            on.update(solve=True, save=True)
    on["stop"] = True
    return on


def summary(progress: dict) -> str:
    step = progress.get("step", "?")
    parts = [
        f"{progress.get('camera', '?')} ({progress.get('mount', '?')}, board {progress.get('board', '?')}): {step}"
    ]
    if progress.get("running"):
        if step == "live":
            parts.append(
                "the board is placed: Live view OFF, then 1. Plan main"
                if progress.get("ready")
                else "place the board as the view says"
            )
        elif progress.get("poses"):
            parts.append(f"pose {progress.get('pose', 0)} of {progress['poses']}")
        else:
            parts.append("running")
    elif progress.get("ok") is not None:
        parts.append("done" if progress["ok"] else "FAILED")
    result = progress.get("result")
    if isinstance(result, dict) and "passed" in result:
        parts.append("calibration PASSED: 6. Save" if result["passed"] else "calibration FAILED")
    return " | ".join(parts)


def view_size(screen: tuple[int, int]) -> tuple[int, int]:
    return (
        max(320, min(VIEW_MAX[0], screen[0] - AROUND[0])),
        max(200, min(VIEW_MAX[1], screen[1] - AROUND[1])),
    )


def photo_maker(most: tuple[int, int] = VIEW_MAX) -> Callable[[bytes], tk.PhotoImage | None] | None:
    try:
        import cv2
        import numpy as np
    except ImportError:
        return None

    def photo(jpeg: bytes) -> tk.PhotoImage | None:
        image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            return None
        height, width = image.shape[:2]
        scale = min(1.0, most[0] / width, most[1] / height)
        if scale < 1.0:
            size = (round(width * scale), round(height * scale))
            image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        ok, png = cv2.imencode(".png", image)
        return tk.PhotoImage(data=base64.b64encode(png.tobytes())) if ok else None

    return photo


class Button(tk.Label):
    def __init__(self, master, text: str, colour: str, command: Callable[[], None], font=None):
        super().__init__(
            master, text=text, bg=colour, fg="white", padx=12, pady=6, relief="raised", bd=2, cursor="hand2"
        )
        if font is not None:
            self.configure(font=font)
        self.colour, self.command, self.enabled = colour, command, True
        self.bind("<ButtonPress-1>", lambda _: self.enabled and self.configure(relief="sunken"))
        self.bind("<ButtonRelease-1>", self._released)

    def _released(self, event) -> None:
        self.configure(relief="raised")
        if 0 <= event.x < self.winfo_width() and 0 <= event.y < self.winfo_height():
            self.invoke()

    def invoke(self) -> None:
        if self.enabled:
            self.command()

    def enable(self, on: bool) -> None:
        if on != self.enabled:
            self.enabled = on
            self.configure(bg=self.colour if on else OFF, cursor="hand2" if on else "arrow")


class Wizard:
    def __init__(self, cell, camera: str, mount: str | None, root: tk.Tk):
        self.cell, self.camera, self.root = cell, camera, root
        self.events: queue.Queue = queue.Queue()
        self.progress: dict | None = None
        self.closed = threading.Event()
        self.last_log = -1
        self.photo: tk.PhotoImage | None = None
        self.view_max = view_size((root.winfo_screenwidth(), root.winfo_screenheight()))
        self.to_photo = photo_maker(self.view_max)
        root.title(f"Calibration {camera} ({getattr(cell, 'host', 'the cell')})")
        root.geometry("+8+8")
        self._build()
        self.ask(f"select {camera}", cell.calibration_select, camera, mount)
        self.poller = threading.Thread(target=self._poll, name="calibration status", daemon=True)
        self.poller.start()
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(DRAIN_MS, self._drain)

    def _build(self) -> None:
        root = self.root
        top = tk.Frame(root)
        top.pack(fill="x", padx=8, pady=(8, 0))
        tk.Label(top, text=f"Camera {self.camera}, mounted").pack(side="left")
        self.mount = tk.StringVar(value="")
        self.mounts = [
            tk.Radiobutton(top, text=m, value=m, variable=self.mount, command=self._mount_chosen) for m in MOUNTS
        ]
        for radio in self.mounts:
            radio.pack(side="left")
        wrap = self.view_max[0] + 200
        tk.Label(root, text=SAFETY, fg=RED, anchor="w", justify="left", wraplength=wrap).pack(
            fill="x", padx=8, pady=(4, 0)
        )

        middle = tk.Frame(root)
        middle.pack(fill="both", expand=True, padx=8, pady=8)
        self.view = tk.Label(
            middle, text="waiting for the calibration's view ...", bg="black", fg="white", width=70, height=14
        )
        self.view.pack(side="left", fill="both", expand=True)
        column = tk.Frame(middle)
        column.pack(side="right", fill="y", padx=(8, 0))
        self.buttons: dict[str, Button] = {}

        def button(name: str, label: str, colour: str, command, font=None) -> None:
            self.buttons[name] = Button(column, label, colour, command, font)
            self.buttons[name].pack(fill="x", pady=2)

        button("live_on", "Live view ON", GREEN, lambda: self._live(True))
        button("live_off", "Live view OFF", GREY, lambda: self._live(False))
        tk.Frame(column, height=12).pack()
        for label, colour, step in STEPS:
            button(step, label, colour, lambda label=label, step=step: self._step(label, step))
        tk.Frame(column, height=12).pack()
        button("stop", "STOP", RED, self.stop, font=("TkDefaultFont", 16, "bold"))

        self.state = tk.Label(root, text="", anchor="w", font=("TkDefaultFont", 11, "bold"))
        self.state.pack(fill="x", padx=8)
        self.summary = tk.Label(root, text="", anchor="w")
        self.summary.pack(fill="x", padx=8)
        self.message = tk.Label(root, text="", anchor="w", justify="left", wraplength=wrap)
        self.message.pack(fill="x", padx=8)
        self.log = scrolledtext.ScrolledText(root, height=LOG_HEIGHT, wrap="word", state="disabled")
        self.log.pack(fill="both", expand=False, padx=8, pady=(4, 8))

    def ask(self, label: str, call: Callable, *args) -> None:
        def asking() -> None:
            try:
                self.events.put(("said", f"{label}: {call(*args)}"))
            except CellError as e:
                self.events.put(("said", f"{label}: refused: {e}"))
            except Exception as e:
                self.events.put(("said", f"{label}: failed: {type(e).__name__}: {e}"))

        threading.Thread(target=asking, name=label, daemon=True).start()

    def _live(self, on: bool) -> None:
        self.ask(f"Live view {'ON' if on else 'OFF'}", self.cell.calibration_live, self.camera, on)

    def _step(self, label: str, step: str) -> None:
        self.ask(label, self.cell.calibration_step, self.camera, step)

    def stop(self) -> None:
        self.ask("STOP", self.cell.calibration_stop)

    def _mount_chosen(self) -> None:
        mount = self.mount.get()
        self.ask(f"mount {mount}", self.cell.calibration_select, self.camera, mount)

    def _poll(self) -> None:
        shown = None
        while not self.closed.is_set():
            try:
                status = self.cell.calibration_status()
                self.events.put(("status", status))
                stamp = status.get("image_stamp") if isinstance(status, dict) else None
                if stamp is not None and stamp != shown:
                    self.events.put(("image", self.cell.calibration_image()))
                    shown = stamp
            except CellError as e:
                self.events.put(("no status", str(e)))
            except Exception as e:
                self.events.put(("no status", f"{type(e).__name__}: {e}"))
            self.closed.wait(POLL_S)

    def _drain(self) -> None:
        if self.closed.is_set():
            return
        while True:
            try:
                kind, what = self.events.get_nowait()
            except queue.Empty:
                break
            if kind == "status":
                self._show_status(what)
            elif kind == "image":
                self._show_image(what)
            elif kind == "no status":
                self._show_status(None, why=what)
            else:
                self.write(what)
        self.root.after(DRAIN_MS, self._drain)

    def _show_status(self, status: dict | None, why: str = "") -> None:
        progress = status.get("progress") if isinstance(status, dict) else None
        self.progress = progress if isinstance(progress, dict) else None
        if status is None:
            self.state.configure(text=f"no status from the cell: {why}")
        else:
            self.state.configure(text=status.get("state") or "")
        if self.progress is not None:
            self.summary.configure(text=summary(self.progress))
            self.message.configure(text=self.progress.get("message") or "")
            if self.progress.get("camera") == self.camera and self.progress.get("mount") in MOUNTS:
                self.mount.set(self.progress["mount"])
        for name, on in controls(self.progress).items():
            if name == "mount":
                for radio in self.mounts:
                    radio.configure(state="normal" if on else "disabled")
            else:
                self.buttons[name].enable(on)
        for number, text in (status or {}).get("log") or []:
            if number > self.last_log:
                self.last_log = number
                self.write(text)

    def _show_image(self, jpeg: bytes) -> None:
        if self.to_photo is None:
            self.view.configure(text=NO_VIEW)
            return
        photo = self.to_photo(jpeg)
        if photo is not None:
            self.view.configure(image=photo, text="", width=0, height=0)
            self.photo = photo

    def write(self, line: str) -> None:
        self.log.configure(state="normal")
        self.log.insert("end", line + "\n")
        extra = int(self.log.index("end-1c").split(".")[0]) - 1 - LOG_LINES
        if extra > 0:
            self.log.delete("1.0", f"{extra + 1}.0")
        self.log.see("end")
        self.log.configure(state="disabled")

    def close(self) -> None:
        progress = self.progress or {}
        if progress.get("running"):
            live = progress.get("step") == "live"
            if not live and not messagebox.askyesno(
                "Calibration", f"{progress.get('step')} is running: the arm may move. Stop it and close?"
            ):
                return
            try:
                if live:
                    self.cell.calibration_live(self.camera, False)
                else:
                    self.cell.calibration_stop()
            except CellError as e:
                what = "slack (freedrive)" if live else "moving"
                messagebox.showerror(
                    "Calibration", f"The cell didn't answer ({e}): the arm may still be {what}. Use the cell's own stop."
                )
                return
        self.closed.set()
        self.root.destroy()


def run(cell, camera: str, mount: str | None = None) -> dict | None:
    if mount is not None and mount not in MOUNTS:
        raise ValueError(f"mount must be one of {', '.join(MOUNTS)} (or None: its last calibration's)")
    try:
        root = tk.Tk()
    except tk.TclError as e:
        raise RuntimeError(f"calibrate opens a window: this Python has no screen to show it on ({e})") from None
    wizard = Wizard(cell, camera, mount, root)
    try:
        root.mainloop()
    finally:
        wizard.closed.set()
    return wizard.progress

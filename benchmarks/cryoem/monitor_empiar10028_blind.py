"""Read-only live view for an EMPIAR-10028 run. Pass the run directory as argv[1]."""

import json
import math
from pathlib import Path
import sys
import time
import tkinter as tk

try:
    from PIL import Image, ImageTk
except ImportError:
    Image = ImageTk = None


BG, FG, MUTED, TRACK = "#101820", "#edf5fa", "#a1b3c3", "#293845"
STATES = {
    "waiting": ("等待启动", MUTED),
    "running": ("运行中", "#52dbc4"),
    "paused": ("已暂停", "#f2c36d"),
    "complete": ("已完成", "#8ce6a9"),
    "error": ("出错", "#ff9187"),
}


def clock_text(seconds):
    hours, rest = divmod(max(0, int(seconds)), 3600)
    minutes, seconds = divmod(rest, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02}"


class Monitor:
    def __init__(self, root, directory):
        self.root = root
        self.progress = directory / "progress.json"
        self.preview = directory / "preview.png"
        self.snapshot = {}
        self.image_key = None
        self.photo = None
        root.title("80S 核糖体 · EMPIAR-10028")
        root.configure(bg=BG)
        root.resizable(False, False)
        root.protocol("WM_DELETE_WINDOW", root.destroy)
        self.pinned = tk.BooleanVar(value=True)
        self.pin()
        self.panel = tk.Frame(root, bg=BG, padx=15, pady=11)
        self.panel.pack()
        self.panel.columnconfigure(0, weight=1)
        self.state = self.label(0, 0, size=10, bold=True)
        tk.Checkbutton(
            self.panel, text="置顶", variable=self.pinned, command=self.pin,
            font=("Microsoft YaHei UI", 9), bg=BG, fg=MUTED, selectcolor=TRACK,
            activebackground=BG, activeforeground=FG, highlightthickness=0,
        ).grid(row=0, column=1, sticky="e")
        self.phase = self.label(1, 0, size=13, bold=True)
        self.count = self.label(1, 1, size=10)
        self.bar = tk.Canvas(self.panel, width=416, height=6, bg=TRACK,
                             highlightthickness=0, borderwidth=0)
        self.bar.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(7, 8))
        self.detail = self.label(3, 0, span=2)
        self.detail.configure(wraplength=415, justify="left", fg=MUTED)
        self.picture = tk.Label(self.panel, bg=BG, borderwidth=0, padx=0, pady=0)
        self.metrics = self.label(5, 0, span=2, bold=True)
        self.metrics.grid_configure(pady=(8, 6))
        self.updated = self.label(6, 0, size=8, color=MUTED)
        self.label(6, 1, size=8, color=MUTED).configure(text="关闭小窗不影响计算")
        self.refresh()

    def label(self, row, column, *, span=1, size=9, color=FG, bold=False):
        widget = tk.Label(self.panel, fg=color, bg=BG, padx=0, pady=0,
                          font=("Microsoft YaHei UI", size, "bold" if bold else "normal"))
        widget.grid(row=row, column=column, columnspan=span, sticky="e" if column else "w")
        return widget

    def pin(self):
        self.root.attributes("-topmost", self.pinned.get())

    def show_preview(self):
        stat = self.preview.stat()
        key = (stat.st_mtime_ns, stat.st_size)
        if key == self.image_key:
            return
        if Image is not None:
            with Image.open(self.preview) as source:
                source.thumbnail((416, 152), Image.Resampling.LANCZOS)
                photo = ImageTk.PhotoImage(source.convert("RGB"))
        else:
            source = tk.PhotoImage(file=str(self.preview))
            scale = max(1, math.ceil(max(source.width() / 416, source.height() / 152)))
            photo = source.subsample(scale)
        self.photo = photo
        self.picture.configure(image=photo)
        self.picture.grid(row=4, column=0, columnspan=2, pady=(9, 2))
        self.image_key = key

    def refresh(self):
        # A producer may be replacing either file. Keep the last valid frame.
        try:
            payload = json.loads(self.progress.read_text(encoding="utf-8-sig"))
            if isinstance(payload, dict):
                self.snapshot = payload
        except (OSError, ValueError):
            pass
        try:
            self.render(self.snapshot)
        except (ValueError, TypeError, OSError, OverflowError):
            self.updated.configure(text="等待完整进度信息")
        try:
            self.show_preview()
        except (OSError, ValueError, SyntaxError, tk.TclError):
            pass
        self.root.after(1000, self.refresh)

    def render(self, data):
        status = data.get("status", "waiting")
        text, color = STATES.get(status, STATES["waiting"])
        done = max(0, int(data.get("done") or 0))
        total = max(0, int(data.get("total") or 0))
        ratio = min(done / total, 1.0) if total else float(status == "complete")
        elapsed = float(data.get("elapsed") or 0)
        stamp = float(data.get("time") or 0)
        if stamp and status == "running":
            elapsed += max(0, time.time() - stamp)
        self.state.configure(text=f"●  {text}", fg=color)
        self.phase.configure(text=data.get("phase") or "80S 从头重构")
        self.count.configure(text=f"{done:,} / {total:,}   {ratio:.1%}" if total else "")
        self.bar.delete("all")
        self.bar.create_rectangle(0, 0, max(416, self.bar.winfo_width()) * ratio, 6,
                                  fill=color, outline="")
        detail = data.get("error") or data.get("detail") or "正在等待进度文件"
        self.detail.configure(text=detail, fg=color if status == "error" else MUTED)
        fsc = data.get("last_fsc")
        resolution = f"{float(fsc):.2f} Å" if fsc is not None and float(fsc) > 0 else "—"
        peak = float(data.get("peak_gib") or 0)
        self.metrics.configure(text=f"用时 {clock_text(elapsed)}     峰值显存 {peak:.2f} GiB"
                                    f"     FSC 分辨率 {resolution}")
        self.updated.configure(text=time.strftime("更新于 %H:%M:%S", time.localtime(stamp))
                               if stamp else "等待更新")


if __name__ == "__main__":
    window = tk.Tk()
    monitor = Monitor(window, Path(sys.argv[1]))
    window.mainloop()

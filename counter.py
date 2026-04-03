"""
RTSP Traffic Analytics  –  YOLOv8 + ByteTrack + CustomTkinter GUI
"""

import cv2
import math
import os
import sys
import threading
import time
import tkinter as tk
from collections import defaultdict, deque

import customtkinter as ctk
import numpy as np
from PIL import Image, ImageTk
from ultralytics import YOLO

try:
    import torch
except ImportError:
    torch = None

# ── CONFIG ──────────────────────────────────────────────────────────
RTSP_URL        = "rtsp://192.168.2.128:554/stream1"
DEFAULT_MODEL   = "yolov8m.pt"
CONF_THRESH     = 0.30
IOU_THRESH      = 0.50
RECONNECT_SEC   = 5
INFER_SIZE      = 1280
UPSCALE         = 1.20
USE_HALF        = True
MIN_TRACK_HITS  = 4
COUNT_TTL_SEC   = 45.0
PERSON_DUP_PX   = 140
VEHICLE_DUP_PX  = 130
MOTION_WINDOW   = 8
VEHICLE_MOVE_PX = 22
RECORD_DIR      = "recordings"
RECORD_CODEC    = "mp4v"
RECORD_FPS_FB   = 20.0

MODEL_OPTIONS = ["yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "yolov8l.pt"]
INFER_OPTIONS = ["640", "960", "1280"]

PERSON_CLS  = 0
VEHICLE_CLS = {1: "Bisiklet", 2: "Araba", 3: "Motorsiklet",
               5: "Otobus",  7: "Kamyon"}

C_PERSON  = (57, 255, 20)
C_VEHICLE = (0, 165, 255)


# ── HELPERS ─────────────────────────────────────────────────────────
class FrameGrabber:
    """Background thread: always holds the most recent RTSP frame."""
    def __init__(self, url):
        self.url = url
        self._cap = None
        self._frame = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self.failed = False

    def start(self):
        self._cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self._cap.isOpened():
            return False
        self._stop.clear()
        self.failed = False
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return True

    def _loop(self):
        while not self._stop.is_set():
            ok, f = self._cap.read()
            if not ok:
                self.failed = True
                break
            with self._lock:
                self._frame = f

    def read(self):
        with self._lock:
            f = self._frame
            if f is None:
                return False, None
            return True, f.copy()

    def release(self):
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        if self._cap:
            self._cap.release()


def is_duplicate(events, cx, cy, now, max_px, ttl):
    while events and (now - events[0][2]) > ttl:
        events.popleft()
    for ex, ey, _ in events:
        dx, dy = cx - ex, cy - ey
        if dx * dx + dy * dy <= max_px * max_px:
            return True
    return False


def has_motion(pts, min_px):
    if len(pts) < 2:
        return False
    dx = pts[-1][0] - pts[0][0]
    dy = pts[-1][1] - pts[0][1]
    return (dx * dx + dy * dy) >= min_px * min_px


def draw_box(frame, box, track_id, cls_id):
    x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
    if cls_id == PERSON_CLS:
        color, label = C_PERSON, f"Kisi #{track_id}"
    else:
        name = VEHICLE_CLS.get(cls_id, "Arac")
        color, label = C_VEHICLE, f"{name} #{track_id}"
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
    cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 6, y1), color, -1)
    cv2.putText(frame, label, (x1 + 3, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 0, 0), 1, cv2.LINE_AA)


def make_writer(w, h, fps):
    os.makedirs(RECORD_DIR, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    path = os.path.join(RECORD_DIR, f"traffic_{ts}.mp4")
    fourcc = cv2.VideoWriter_fourcc(*RECORD_CODEC)
    wr = cv2.VideoWriter(path, fourcc, fps, (w, h))
    return (wr, path) if wr.isOpened() else (None, "")


# ── INFERENCE THREAD ────────────────────────────────────────────────
class InferenceWorker:
    """Runs YOLO tracking in a background thread, produces annotated frames."""
    def __init__(self, device, half):
        self._device = device
        self._half = half
        self._model = None
        self._model_path = ""
        self._grabber = None
        self._stop = threading.Event()
        self._thread = None
        self._lock = threading.Lock()

        self._result_frame = None
        self._persons = set()
        self._vehicles = set()
        self._hits = defaultdict(int)
        self._vtracks = defaultdict(lambda: deque(maxlen=MOTION_WINDOW))
        self._p_events = deque()
        self._v_events = deque()
        self._allowed = [PERSON_CLS] + list(VEHICLE_CLS.keys())
        self._fps_buf = deque(maxlen=30)
        self._fps = 0.0

        self.conf = CONF_THRESH
        self.iou = IOU_THRESH
        self.infer_size = INFER_SIZE
        self.upscale = UPSCALE
        self.min_hits = MIN_TRACK_HITS
        self.vmove = VEHICLE_MOVE_PX
        self.model_loading = False

    def set_model(self, path):
        if path == self._model_path:
            return
        self.model_loading = True
        def _load():
            try:
                m = YOLO(path)
                with self._lock:
                    self._model = m
                    self._model_path = path
            except Exception:
                pass
            finally:
                self.model_loading = False
        threading.Thread(target=_load, daemon=True).start()

    @property
    def model_path(self):
        return self._model_path

    def set_grabber(self, grabber):
        self._grabber = grabber

    def start(self):
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def get_display(self):
        """Returns (frame_rgb_bytes, w, h, fps, n_person, n_vehicle) or None."""
        with self._lock:
            if self._result_frame is None:
                return None
            return self._result_frame

    def reset_counters(self):
        with self._lock:
            self._persons.clear()
            self._vehicles.clear()
            self._hits.clear()
            self._vtracks.clear()
            self._p_events.clear()
            self._v_events.clear()

    @property
    def person_count(self):
        return len(self._persons)

    @property
    def vehicle_count(self):
        return len(self._vehicles)

    @property
    def fps(self):
        return self._fps

    def _loop(self):
        t_prev = time.time()
        while not self._stop.is_set():
            if self._grabber is None or self._model is None:
                time.sleep(0.02)
                continue

            if self._grabber.failed:
                time.sleep(0.05)
                continue

            ok, frame = self._grabber.read()
            if not ok:
                time.sleep(0.005)
                continue

            t_now = time.time()
            dt = max(t_now - t_prev, 1e-6)
            self._fps_buf.append(1.0 / dt)
            self._fps = sum(self._fps_buf) / len(self._fps_buf)
            t_prev = t_now

            conf = self.conf
            iou = self.iou
            infer_size = self.infer_size
            upscale = self.upscale
            min_hits = self.min_hits
            vmove = self.vmove

            inf = frame
            sb = 1.0
            if upscale > 1.01:
                inf = cv2.resize(frame, None, fx=upscale, fy=upscale,
                                 interpolation=cv2.INTER_LINEAR)
                sb = 1.0 / upscale

            with self._lock:
                model = self._model
            if model is None:
                continue

            res = model.track(
                inf, persist=True, classes=self._allowed,
                conf=conf, iou=iou, tracker="bytetrack.yaml",
                imgsz=infer_size, device=self._device,
                half=self._half, verbose=False
            )[0]

            if res.boxes.id is not None:
                ids = res.boxes.id.int().cpu().tolist()
                clss = res.boxes.cls.int().cpu().tolist()
                bxs = res.boxes.xyxy.cpu().tolist()
                if sb != 1.0:
                    bxs = [[c * sb for c in b] for b in bxs]

                for tid, cls, box in zip(ids, clss, bxs):
                    key = (cls, tid)
                    self._hits[key] += 1
                    if self._hits[key] < min_hits:
                        continue

                    cx = int((box[0] + box[2]) * 0.5)
                    cy = int((box[1] + box[3]) * 0.5)
                    now = time.time()

                    if cls == PERSON_CLS:
                        draw_box(frame, box, tid, cls)
                        if tid not in self._persons:
                            if not is_duplicate(self._p_events, cx, cy, now,
                                                PERSON_DUP_PX, COUNT_TTL_SEC):
                                self._persons.add(tid)
                                self._p_events.append((cx, cy, now))
                    elif cls in VEHICLE_CLS:
                        self._vtracks[tid].append((cx, cy))
                        moving = has_motion(self._vtracks[tid], vmove)
                        if moving:
                            draw_box(frame, box, tid, cls)
                        if tid not in self._vehicles and moving:
                            if not is_duplicate(self._v_events, cx, cy, now,
                                                VEHICLE_DUP_PX, COUNT_TTL_SEC):
                                self._vehicles.add(tid)
                                self._v_events.append((cx, cy, now))

            with self._lock:
                self._result_frame = frame


# ── APPLICATION ─────────────────────────────────────────────────────
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


class TrafficApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("RTSP Traffic Analytics")
        self.geometry("1440x810")
        self.minsize(1100, 600)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        self._has_cuda = bool(torch and torch.cuda.is_available())
        self._half = bool(USE_HALF and self._has_cuda)
        self._device = 0 if self._has_cuda else "cpu"

        self._worker = InferenceWorker(self._device, self._half)
        self._grabber = None
        self._writer = None
        self._is_rec = False
        self._rec_t0 = 0.0
        self._rec_fps = RECORD_FPS_FB
        self._attempt = 0
        self._last_sidebar_update = 0
        self._photo = None

        self._build_ui()
        self._worker.set_model(DEFAULT_MODEL)
        self._worker.start()
        self.after(300, self._connect_stream)

    # ── UI ──────────────────────────────────────────────────────────
    def _build_ui(self):
        self.grid_columnconfigure(0, weight=1)
        self.grid_columnconfigure(1, weight=0)
        self.grid_rowconfigure(0, weight=1)

        # Video area - raw tk.Canvas is much faster than CTkImage per frame
        self._video_frame = ctk.CTkFrame(self, fg_color="#111111",
                                         corner_radius=0)
        self._video_frame.grid(row=0, column=0, sticky="nsew")
        self._canvas = tk.Canvas(self._video_frame, bg="#111111",
                                 highlightthickness=0)
        self._canvas.pack(fill="both", expand=True)

        # Sidebar
        sidebar_w = 320
        self._sidebar = ctk.CTkScrollableFrame(
            self, width=sidebar_w, corner_radius=0, fg_color="#1a1a1a")
        self._sidebar.grid(row=0, column=1, sticky="nsew")

        ctk.CTkLabel(
            self._sidebar, text="TRAFFIC\nANALYTICS",
            font=ctk.CTkFont(size=22, weight="bold"),
            text_color="#f0a828", justify="left"
        ).pack(anchor="w", padx=16, pady=(18, 4))
        ctk.CTkLabel(
            self._sidebar, text="YOLOv8 + ByteTrack",
            font=ctk.CTkFont(size=12), text_color="#888"
        ).pack(anchor="w", padx=16, pady=(0, 12))

        ctk.CTkFrame(self._sidebar, height=2, fg_color="#333"
                     ).pack(fill="x", padx=12, pady=4)

        # Stats
        sf = ctk.CTkFrame(self._sidebar, fg_color="transparent")
        sf.pack(fill="x", padx=12, pady=8)
        sf.grid_columnconfigure((0, 1), weight=1)
        self._card_person = self._stat_card(sf, "KISI", "0", "#14cc14", 0, 0)
        self._card_vehicle = self._stat_card(sf, "ARAC", "0", "#00aaff", 0, 1)

        info = ctk.CTkFrame(self._sidebar, fg_color="#222", corner_radius=10)
        info.pack(fill="x", padx=12, pady=(4, 8))

        self._lbl_fps = ctk.CTkLabel(info, text="FPS: --",
                                     font=ctk.CTkFont(size=13),
                                     text_color="#aaa")
        self._lbl_fps.pack(anchor="w", padx=12, pady=(8, 2))
        self._lbl_device = ctk.CTkLabel(
            info,
            text=f"GPU: {'CUDA' if self._has_cuda else 'CPU'}"
                 f"  |  FP16: {'On' if self._half else 'Off'}",
            font=ctk.CTkFont(size=12), text_color="#777")
        self._lbl_device.pack(anchor="w", padx=12, pady=(0, 2))
        self._lbl_model = ctk.CTkLabel(info, text="Model: --",
                                       font=ctk.CTkFont(size=12),
                                       text_color="#777")
        self._lbl_model.pack(anchor="w", padx=12, pady=(0, 2))
        self._lbl_status = ctk.CTkLabel(info, text="Durum: Baglaniyor...",
                                        font=ctk.CTkFont(size=12),
                                        text_color="#f0a828")
        self._lbl_status.pack(anchor="w", padx=12, pady=(0, 8))

        ctk.CTkFrame(self._sidebar, height=2, fg_color="#333"
                     ).pack(fill="x", padx=12, pady=4)

        # Record
        self._rec_label = ctk.CTkLabel(self._sidebar, text="",
                                       font=ctk.CTkFont(size=12),
                                       text_color="#888")
        self._rec_label.pack(anchor="w", padx=16, pady=(8, 2))
        self._btn_rec = ctk.CTkButton(
            self._sidebar, text="⏺  Kayit Baslat",
            fg_color="#cc3333", hover_color="#aa2222",
            font=ctk.CTkFont(size=14, weight="bold"),
            height=40, command=self._toggle_record)
        self._btn_rec.pack(fill="x", padx=12, pady=(2, 10))

        ctk.CTkFrame(self._sidebar, height=2, fg_color="#333"
                     ).pack(fill="x", padx=12, pady=4)

        # Settings
        ctk.CTkLabel(self._sidebar, text="AYARLAR",
                     font=ctk.CTkFont(size=14, weight="bold"),
                     text_color="#ccc"
                     ).pack(anchor="w", padx=16, pady=(10, 6))

        self._var_model = ctk.StringVar(value=DEFAULT_MODEL)
        ctk.CTkLabel(self._sidebar, text="Model",
                     font=ctk.CTkFont(size=12), text_color="#999"
                     ).pack(anchor="w", padx=16, pady=(4, 0))
        ctk.CTkOptionMenu(
            self._sidebar, values=MODEL_OPTIONS,
            variable=self._var_model, command=self._on_model_change,
            width=260, height=32
        ).pack(padx=16, pady=(2, 6), anchor="w")

        self._sld_conf = self._slider("Confidence", CONF_THRESH, 0.05, 0.95)
        self._sld_iou = self._slider("IOU Threshold", IOU_THRESH, 0.10, 0.95)

        ctk.CTkLabel(self._sidebar, text="Infer Size",
                     font=ctk.CTkFont(size=12), text_color="#999"
                     ).pack(anchor="w", padx=16, pady=(4, 0))
        self._var_infer = ctk.StringVar(value=str(INFER_SIZE))
        ctk.CTkOptionMenu(
            self._sidebar, values=INFER_OPTIONS,
            variable=self._var_infer, width=260, height=32
        ).pack(padx=16, pady=(2, 6), anchor="w")

        self._sld_upscale = self._slider("Upscale", UPSCALE, 1.0, 2.0)
        self._sld_minhits = self._slider("Min Track Hits", MIN_TRACK_HITS,
                                         1, 20, is_int=True)
        self._sld_vmove = self._slider("Vehicle Move Px", VEHICLE_MOVE_PX,
                                       2, 100, is_int=True)

        ctk.CTkFrame(self._sidebar, height=2, fg_color="#333"
                     ).pack(fill="x", padx=12, pady=(10, 4))
        ctk.CTkButton(
            self._sidebar, text="Sayaclari Sifirla",
            fg_color="#444", hover_color="#555",
            font=ctk.CTkFont(size=13), height=34,
            command=self._worker.reset_counters
        ).pack(fill="x", padx=12, pady=(8, 16))

    def _stat_card(self, parent, title, value, color, row, col):
        c = ctk.CTkFrame(parent, fg_color="#222", corner_radius=12)
        c.grid(row=row, column=col, padx=4, pady=4, sticky="nsew")
        ctk.CTkLabel(c, text=title, font=ctk.CTkFont(size=11),
                     text_color="#999").pack(pady=(10, 0))
        lbl = ctk.CTkLabel(c, text=value,
                           font=ctk.CTkFont(size=30, weight="bold"),
                           text_color=color)
        lbl.pack(pady=(0, 10))
        return lbl

    def _slider(self, label, default, lo, hi, is_int=False):
        ctk.CTkLabel(self._sidebar, text=label,
                     font=ctk.CTkFont(size=12), text_color="#999"
                     ).pack(anchor="w", padx=16, pady=(4, 0))
        fr = ctk.CTkFrame(self._sidebar, fg_color="transparent")
        fr.pack(fill="x", padx=16, pady=(0, 6))
        vl = ctk.CTkLabel(
            fr, text=str(int(default) if is_int else f"{default:.2f}"),
            font=ctk.CTkFont(size=12), text_color="#ddd", width=40)
        vl.pack(side="right", padx=(4, 0))

        def _cb(v):
            vl.configure(text=(str(int(float(v))) if is_int
                               else f"{float(v):.2f}"))

        s = ctk.CTkSlider(fr, from_=lo, to=hi,
                          number_of_steps=int((hi - lo) if is_int else 100),
                          command=_cb)
        s.set(default)
        s.pack(side="left", fill="x", expand=True)
        return s

    # ── MODEL ───────────────────────────────────────────────────────
    def _on_model_change(self, val):
        self._worker.set_model(val)

    # ── STREAM ──────────────────────────────────────────────────────
    def _connect_stream(self):
        self._attempt += 1
        self._lbl_status.configure(
            text=f"Baglaniyor... (#{self._attempt})", text_color="#f0a828")

        if self._grabber:
            self._grabber.release()
        self._grabber = FrameGrabber(RTSP_URL)
        if not self._grabber.start():
            self._lbl_status.configure(
                text=f"Baglanamadi. {RECONNECT_SEC}s sonra tekrar...",
                text_color="#ff4444")
            self.after(RECONNECT_SEC * 1000, self._connect_stream)
            return

        self._worker.set_grabber(self._grabber)
        self._lbl_status.configure(text="Durum: Canli", text_color="#44cc44")
        self._display_loop()

    # ── DISPLAY LOOP (runs on main thread, lightweight) ─────────────
    def _display_loop(self):
        if self._grabber and self._grabber.failed:
            self._lbl_status.configure(
                text="Akis kesildi, tekrar baglaniyor...",
                text_color="#f0a828")
            self.after(RECONNECT_SEC * 1000, self._connect_stream)
            return

        frame = self._worker.get_display()
        if frame is not None:
            cw = self._canvas.winfo_width() or 960
            ch = self._canvas.winfo_height() or 540
            if cw < 10 or ch < 10:
                cw, ch = 960, 540

            display = cv2.resize(frame, (cw, ch),
                                 interpolation=cv2.INTER_NEAREST)

            if self._is_rec and self._writer:
                rec = cv2.resize(frame, (1280, 720),
                                 interpolation=cv2.INTER_LINEAR)
                self._writer.write(rec)

            rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb)
            self._photo = ImageTk.PhotoImage(image=img)
            self._canvas.delete("all")
            self._canvas.create_image(0, 0, anchor="nw", image=self._photo)

        # Push settings to worker (cheap reads)
        self._worker.conf = self._sld_conf.get()
        self._worker.iou = self._sld_iou.get()
        self._worker.infer_size = int(self._var_infer.get())
        self._worker.upscale = self._sld_upscale.get()
        self._worker.min_hits = int(self._sld_minhits.get())
        self._worker.vmove = int(self._sld_vmove.get())

        # Sidebar updates throttled to ~5 Hz
        now = time.time()
        if now - self._last_sidebar_update > 0.20:
            self._last_sidebar_update = now
            self._card_person.configure(
                text=str(self._worker.person_count))
            self._card_vehicle.configure(
                text=str(self._worker.vehicle_count))
            self._lbl_fps.configure(
                text=f"FPS: {self._worker.fps:.1f}")
            mp = self._worker.model_path
            if mp:
                self._lbl_model.configure(text=f"Model: {mp}")
            if self._worker.model_loading:
                self._lbl_status.configure(
                    text="Model yukleniyor...", text_color="#f0a828")
            elif self._grabber and not self._grabber.failed:
                if not self._is_rec:
                    self._lbl_status.configure(
                        text="Durum: Canli", text_color="#44cc44")

            if self._is_rec:
                el = time.time() - self._rec_t0
                ts = time.strftime("%H:%M:%S", time.gmtime(int(el)))
                self._rec_label.configure(
                    text=f"⏺  Kayit: {ts}  ({self._rec_fps:.0f} FPS)",
                    text_color="#ff4444")

        self.after(1, self._display_loop)

    # ── RECORD ──────────────────────────────────────────────────────
    def _toggle_record(self):
        if not self._is_rec:
            fps = self._worker.fps
            fps = max(8, min(30, fps)) if fps > 0 else RECORD_FPS_FB
            self._rec_fps = fps
            wr, path = make_writer(1280, 720, fps)
            if wr:
                self._writer = wr
                self._is_rec = True
                self._rec_t0 = time.time()
                self._btn_rec.configure(text="⏹  Kayit Durdur",
                                        fg_color="#228822",
                                        hover_color="#116611")
                self._lbl_status.configure(
                    text=f"Kayit: {os.path.basename(path)}",
                    text_color="#ff4444")
        else:
            self._is_rec = False
            if self._writer:
                self._writer.release()
                self._writer = None
            self._btn_rec.configure(text="⏺  Kayit Baslat",
                                    fg_color="#cc3333",
                                    hover_color="#aa2222")
            self._rec_label.configure(text="", text_color="#888")
            self._lbl_status.configure(text="Durum: Canli",
                                       text_color="#44cc44")

    # ── CLOSE ───────────────────────────────────────────────────────
    def _on_close(self):
        self._worker.stop()
        if self._writer:
            self._writer.release()
        if self._grabber:
            self._grabber.release()
        self.destroy()
        sys.exit(0)


if __name__ == "__main__":
    app = TrafficApp()
    app.mainloop()

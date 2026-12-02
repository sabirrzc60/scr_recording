import os
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import messagebox
import cv2
import mss
import numpy as np
from PIL import Image, ImageDraw, ImageTk
from scipy.io.wavfile import write as write_wav
import sounddevice as sd


ABOUT_TEXT = (
    "This is the product Mauood Raza Research Foundation ,  "
    "MRRF Studio v0.1, licence Free"
)


class CameraBubbleWindow(tk.Toplevel):
    """Floating circular webcam window that can be dragged and fixed anywhere on screen."""

    def __init__(self, master, diameter=210, border_color="#22c55e", border_px=3):
        super().__init__(master)
        self.diameter = diameter
        self.border_color = border_color
        self.border_px = border_px
        self._drag_x = 0
        self._drag_y = 0
        self._photo = None

        self.title("MRRF Camera Bubble")
        self.overrideredirect(True)
        self.attributes("-topmost", True)

        self._key_color = "#010203"
        self.configure(bg=self._key_color)
        if os.name == "nt":
            try:
                self.wm_attributes("-transparentcolor", self._key_color)
            except tk.TclError:
                pass

        screen_w = self.winfo_screenwidth()
        screen_h = self.winfo_screenheight()
        init_x = max(20, screen_w - self.diameter - 40)
        init_y = max(20, screen_h - self.diameter - 110)
        self.geometry(f"{self.diameter}x{self.diameter}+{init_x}+{init_y}")

        self.canvas = tk.Canvas(
            self,
            width=self.diameter,
            height=self.diameter,
            bg=self._key_color,
            highlightthickness=0,
            bd=0,
            cursor="fleur",
        )
        self.canvas.pack(fill=tk.BOTH, expand=True)

        self.canvas.bind("<ButtonPress-1>", self._start_drag)
        self.canvas.bind("<B1-Motion>", self._on_drag)

        self._draw_placeholder()

    def _start_drag(self, event):
        self._drag_x = event.x
        self._drag_y = event.y

    def _on_drag(self, event):
        x = self.winfo_x() + (event.x - self._drag_x)
        y = self.winfo_y() + (event.y - self._drag_y)
        self.geometry(f"+{x}+{y}")

    def _draw_placeholder(self):
        self.canvas.delete("all")
        pad = self.border_px
        self.canvas.create_oval(
            pad,
            pad,
            self.diameter - pad,
            self.diameter - pad,
            fill="#0f172a",
            outline=self.border_color,
            width=self.border_px,
        )
        self.canvas.create_text(
            self.diameter // 2,
            self.diameter // 2,
            text="MRRF\nCAM",
            fill="#e2e8f0",
            font=("Segoe UI", 11, "bold"),
            justify="center",
        )

    def update_frame(self, bgr_frame):
        if bgr_frame is None or not self.winfo_exists():
            return

        d = self.diameter
        square = cv2.resize(bgr_frame, (d, d), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(square, cv2.COLOR_BGR2RGB)

        mask_img = Image.new("L", (d, d), 0)
        draw = ImageDraw.Draw(mask_img)
        draw.ellipse((0, 0, d - 1, d - 1), fill=255)

        pil_rgba = Image.fromarray(rgb).convert("RGBA")
        pil_rgba.putalpha(mask_img)

        self._photo = ImageTk.PhotoImage(pil_rgba)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self._photo)
        pad = max(1, self.border_px // 2)
        self.canvas.create_oval(
            pad,
            pad,
            d - pad,
            d - pad,
            outline=self.border_color,
            width=self.border_px,
        )


class MRRFStudio:

    def __init__(self, root):
        self.root = root
        self.root.title("MRRF Studio")
        self.root.configure(bg="#0f172a")
        self.root.attributes("-topmost", True)
        self.root.resizable(False, False)
        self.root.protocol("WM_DELETE_WINDOW", self.exit_app)

        self.cap = None
        self.recording = False
        self.paused = False
        self.mini_mode = False
        self.after_id = None
        self.about_win = None

        # Balanced capture settings to avoid CPU lag and sound delay
        self.out_w = 1280
        self.out_h = 720
        self.target_fps = 15.0

        self.latest_cam_frame = None
        self.last_raw_frame = None

        # Disk streaming & sync state
        self.video_writer = None
        self.writer_lock = threading.Lock()
        self.active_seconds = 0.0
        self.last_perf_time = None
        self.written_frames = 0

        self.record_thread = None
        self.audio_frames = []
        self.audio_stream = None
        self.sample_rate = 44100
        self.temp_video_path = None
        self.temp_audio_path = None
        self.final_mp4_path = None

        self.output_dir = "captures"
        os.makedirs(self.output_dir, exist_ok=True)

        self.bubble_win = CameraBubbleWindow(self.root, diameter=210)
        self.create_sleek_bar()
        self._position_bar_top_center()

    def resource_path(self, relative_path):
        base_path = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
        return os.path.join(base_path, relative_path)

    def _position_bar_top_center(self):
        self.root.update_idletasks()
        w = self.root.winfo_reqwidth()
        screen_w = self.root.winfo_screenwidth()
        x = max(10, (screen_w - w) // 2)
        self.root.geometry(f"+{x}+14")

    def open_about_window(self):
        if self.about_win is not None and self.about_win.winfo_exists():
            self.about_win.lift()
            self.about_win.focus_force()
            return

        win = tk.Toplevel(self.root)
        win.title("About MRRF Studio")
        win.configure(bg="#0f172a")
        win.attributes("-topmost", True)
        win.resizable(False, False)
        self.about_win = win

        frame = tk.Frame(
            win,
            bg="#111827",
            padx=20,
            pady=16,
            highlightthickness=1,
            highlightbackground="#334155",
        )
        frame.pack(fill=tk.BOTH, expand=True)

        tk.Label(
            frame,
            text="About MRRF Studio",
            bg="#111827",
            fg="#f8fafc",
            font=("Segoe UI", 11, "bold"),
        ).pack(anchor="w", pady=(0, 8))

        tk.Label(
            frame,
            text=ABOUT_TEXT,
            bg="#111827",
            fg="#e2e8f0",
            font=("Segoe UI", 9),
            wraplength=340,
            justify="left",
        ).pack(anchor="w", pady=(0, 14))

        tk.Button(
            frame,
            text="Close",
            bg="#2563eb",
            activebackground="#1d4ed8",
            fg="white",
            font=("Segoe UI", 9, "bold"),
            bd=0,
            relief=tk.FLAT,
            padx=14,
            pady=5,
            cursor="hand2",
            command=win.destroy,
        ).pack(anchor="e")

        win.update_idletasks()
        ww = win.winfo_reqwidth()
        wh = win.winfo_reqheight()
        sx = (win.winfo_screenwidth() - ww) // 2
        sy = (win.winfo_screenheight() - wh) // 2
        win.geometry(f"+{max(10, sx)}+{max(10, sy)}")

    def create_sleek_bar(self):
        self.full_bar = tk.Frame(
            self.root,
            bg="#111827",
            padx=10,
            pady=6,
            highlightthickness=1,
            highlightbackground="#334155",
        )
        self.full_bar.pack(fill=tk.BOTH, expand=True)

        self.mini_bar = tk.Frame(
            self.root,
            bg="#111827",
            padx=8,
            pady=5,
            highlightthickness=1,
            highlightbackground="#334155",
        )

        menubar = tk.Menu(self.root)
        about_menu = tk.Menu(menubar, tearoff=0)
        about_menu.add_command(label="About MRRF Studio", command=self.open_about_window)
        menubar.add_cascade(label="About", menu=about_menu)
        self.root.config(menu=menubar)

        tk.Label(
            self.full_bar,
            text="MRRF Studio",
            bg="#111827",
            fg="#f8fafc",
            font=("Segoe UI", 9, "bold"),
        ).pack(side=tk.LEFT, padx=(0, 10))

        self.include_screen_var = tk.BooleanVar(value=True)
        self.include_mic_var = tk.BooleanVar(value=True)

        tk.Checkbutton(
            self.full_bar,
            text="Screen",
            variable=self.include_screen_var,
            bg="#111827",
            fg="#cbd5e1",
            selectcolor="#1e293b",
            activebackground="#111827",
            activeforeground="#ffffff",
            font=("Segoe UI", 8),
        ).pack(side=tk.LEFT, padx=(0, 4))

        tk.Checkbutton(
            self.full_bar,
            text="Voice",
            variable=self.include_mic_var,
            bg="#111827",
            fg="#cbd5e1",
            selectcolor="#1e293b",
            activebackground="#111827",
            activeforeground="#ffffff",
            font=("Segoe UI", 8),
        ).pack(side=tk.LEFT, padx=(0, 8))

        small_btn = {
            "font": ("Segoe UI", 8, "bold"),
            "fg": "white",
            "bd": 0,
            "relief": tk.FLAT,
            "padx": 8,
            "pady": 4,
            "cursor": "hand2",
        }

        self.btn_cam_full = tk.Button(
            self.full_bar,
            text="Cam On",
            bg="#16a34a",
            activebackground="#15803d",
            command=self.start_camera,
            **small_btn,
        )
        self.btn_cam_full.pack(side=tk.LEFT, padx=2)

        self.btn_photo_full = tk.Button(
            self.full_bar,
            text="Snap",
            bg="#2563eb",
            activebackground="#1d4ed8",
            command=self.capture_photo,
            state=tk.DISABLED,
            **small_btn,
        )
        self.btn_photo_full.pack(side=tk.LEFT, padx=2)

        self.btn_rec_full = tk.Button(
            self.full_bar,
            text="● Rec",
            bg="#dc2626",
            activebackground="#b91c1c",
            command=self.start_recording,
            state=tk.DISABLED,
            **small_btn,
        )
        self.btn_rec_full.pack(side=tk.LEFT, padx=2)

        self.btn_pause_full = tk.Button(
            self.full_bar,
            text="❚❚ Pause",
            bg="#d97706",
            activebackground="#b45309",
            command=self.pause_recording,
            state=tk.DISABLED,
            **small_btn,
        )
        self.btn_pause_full.pack(side=tk.LEFT, padx=2)

        self.btn_resume_full = tk.Button(
            self.full_bar,
            text="▶ Resume",
            bg="#0d9488",
            activebackground="#0f766e",
            command=self.resume_recording,
            state=tk.DISABLED,
            **small_btn,
        )
        self.btn_resume_full.pack(side=tk.LEFT, padx=2)

        self.btn_stop_full = tk.Button(
            self.full_bar,
            text="■ Stop",
            bg="#7c3aed",
            activebackground="#6d28d9",
            command=self.stop_recording,
            state=tk.DISABLED,
            **small_btn,
        )
        self.btn_stop_full.pack(side=tk.LEFT, padx=2)

        self.status_lbl = tk.Label(
            self.full_bar,
            text="Ready",
            bg="#111827",
            fg="#94a3b8",
            font=("Segoe UI", 8),
        )
        self.status_lbl.pack(side=tk.LEFT, padx=(8, 6))

        tk.Button(
            self.full_bar,
            text="About",
            bg="#1e293b",
            activebackground="#334155",
            command=self.open_about_window,
            **small_btn,
        ).pack(side=tk.LEFT, padx=2)

        tk.Button(
            self.full_bar,
            text="— Mini",
            bg="#334155",
            activebackground="#475569",
            command=self.toggle_mini_mode,
            **small_btn,
        ).pack(side=tk.LEFT, padx=2)

        tk.Button(
            self.full_bar,
            text="✕",
            bg="#475569",
            activebackground="#64748b",
            command=self.exit_app,
            **small_btn,
        ).pack(side=tk.LEFT, padx=(2, 0))

        mini_btn = {
            "font": ("Segoe UI", 8, "bold"),
            "fg": "white",
            "bd": 0,
            "relief": tk.FLAT,
            "padx": 9,
            "pady": 4,
            "cursor": "hand2",
        }

        self.btn_rec_mini = tk.Button(
            self.mini_bar,
            text="● Rec",
            bg="#dc2626",
            activebackground="#b91c1c",
            command=self.start_recording,
            state=tk.DISABLED,
            **mini_btn,
        )
        self.btn_rec_mini.pack(side=tk.LEFT, padx=2)

        self.btn_pause_resume_mini = tk.Button(
            self.mini_bar,
            text="❚❚ Pause",
            bg="#d97706",
            activebackground="#b45309",
            command=self._mini_pause_or_resume,
            state=tk.DISABLED,
            **mini_btn,
        )
        self.btn_pause_resume_mini.pack(side=tk.LEFT, padx=2)

        self.btn_stop_mini = tk.Button(
            self.mini_bar,
            text="■ Stop",
            bg="#7c3aed",
            activebackground="#6d28d9",
            command=self.stop_recording,
            state=tk.DISABLED,
            **mini_btn,
        )
        self.btn_stop_mini.pack(side=tk.LEFT, padx=2)

        tk.Button(
            self.mini_bar,
            text="+",
            bg="#334155",
            activebackground="#475569",
            command=self.toggle_mini_mode,
            **mini_btn,
        ).pack(side=tk.LEFT, padx=(4, 0))

    def toggle_mini_mode(self):
        self.mini_mode = not self.mini_mode
        if self.mini_mode:
            self.full_bar.pack_forget()
            self.mini_bar.pack(fill=tk.BOTH, expand=True)
        else:
            self.mini_bar.pack_forget()
            self.full_bar.pack(fill=tk.BOTH, expand=True)
        self._position_bar_top_center()

    def _mini_pause_or_resume(self):
        if self.recording and not self.paused:
            self.pause_recording()
        elif self.recording and self.paused:
            self.resume_recording()

    def _sync_button_states(self):
        cam_open = self.cap is not None and self.cap.isOpened()

        self.btn_cam_full.config(state=tk.DISABLED if cam_open else tk.NORMAL)
        self.btn_photo_full.config(state=tk.NORMAL if cam_open else tk.DISABLED)

        if not cam_open:
            self.btn_rec_full.config(state=tk.DISABLED)
            self.btn_rec_mini.config(state=tk.DISABLED)
            self.btn_pause_full.config(state=tk.DISABLED)
            self.btn_resume_full.config(state=tk.DISABLED)
            self.btn_pause_resume_mini.config(state=tk.DISABLED, text="❚❚ Pause", bg="#d97706")
            self.btn_stop_full.config(state=tk.DISABLED)
            self.btn_stop_mini.config(state=tk.DISABLED)
            return

        if not self.recording:
            self.btn_rec_full.config(state=tk.NORMAL)
            self.btn_rec_mini.config(state=tk.NORMAL)
            self.btn_pause_full.config(state=tk.DISABLED)
            self.btn_resume_full.config(state=tk.DISABLED)
            self.btn_pause_resume_mini.config(state=tk.DISABLED, text="❚❚ Pause", bg="#d97706")
            self.btn_stop_full.config(state=tk.DISABLED)
            self.btn_stop_mini.config(state=tk.DISABLED)
        elif not self.paused:
            self.btn_rec_full.config(state=tk.DISABLED)
            self.btn_rec_mini.config(state=tk.DISABLED)
            self.btn_pause_full.config(state=tk.NORMAL)
            self.btn_resume_full.config(state=tk.DISABLED)
            self.btn_pause_resume_mini.config(state=tk.NORMAL, text="❚❚ Pause", bg="#d97706")
            self.btn_stop_full.config(state=tk.NORMAL)
            self.btn_stop_mini.config(state=tk.NORMAL)
        else:
            self.btn_rec_full.config(state=tk.DISABLED)
            self.btn_rec_mini.config(state=tk.DISABLED)
            self.btn_pause_full.config(state=tk.DISABLED)
            self.btn_resume_full.config(state=tk.NORMAL)
            self.btn_pause_resume_mini.config(state=tk.NORMAL, text="▶ Resume", bg="#0d9488")
            self.btn_stop_full.config(state=tk.NORMAL)
            self.btn_stop_mini.config(state=tk.NORMAL)

    def _open_camera_device(self):
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY] if os.name == "nt" else [cv2.CAP_ANY]
        for backend in backends:
            for idx in (0, 1, 2):
                cap = cv2.VideoCapture(idx, backend)
                if cap.isOpened():
                    ret, frame = cap.read()
                    if ret and frame is not None:
                        return cap, idx
                cap.release()
        return None, None

    def start_camera(self):
        if self.cap is not None and self.cap.isOpened():
            return

        self.status_lbl.config(text="Opening Cam...")
        self.root.update_idletasks()

        cap, cam_idx = self._open_camera_device()
        if cap is None:
            self.status_lbl.config(text="Cam Error")
            messagebox.showerror(
                "MRRF Studio — Camera Error",
                "Unable to open webcam.\n\n"
                "1. Enable Camera access for desktop apps in Windows Settings.\n"
                "2. Close other apps using the webcam.",
            )
            return

        self.cap = cap
        self._sync_button_states()
        self.status_lbl.config(text=f"Cam {cam_idx} Ready")
        self.update_frame()

    def update_frame(self):
        if self.cap is None or not self.cap.isOpened():
            return

        ret, frame = self.cap.read()
        if ret and frame is not None:
            clean_frame = frame.copy()
            self.last_raw_frame = clean_frame
            self.latest_cam_frame = clean_frame

            if self.bubble_win is not None and self.bubble_win.winfo_exists():
                self.bubble_win.update_frame(clean_frame)

        self.after_id = self.root.after(20, self.update_frame)

    def capture_photo(self):
        if self.last_raw_frame is None:
            messagebox.showwarning("MRRF Studio", "Start camera first to capture a photo.")
            return

        filename = os.path.join(self.output_dir, f"mrrf_photo_{int(time.time())}.png")
        cv2.imwrite(filename, self.last_raw_frame)
        messagebox.showinfo("Photo Saved!", "Image saved successfully!")

    def _audio_callback(self, indata, frames, time_info, status):
        if self.recording and not self.paused:
            self.audio_frames.append(indata.copy())

    def _make_circular_cam_patch(self, cam_bgr, diameter=150, border_color=(34, 197, 94), border_px=3):
        square = cv2.resize(cam_bgr, (diameter, diameter), interpolation=cv2.INTER_AREA)
        radius = diameter // 2
        center = (radius, radius)

        mask = np.zeros((diameter, diameter), dtype=np.uint8)
        cv2.circle(mask, center, radius, 255, -1)

        circle_img = cv2.bitwise_and(square, square, mask=mask)
        if border_px > 0:
            cv2.circle(circle_img, center, max(1, radius - border_px // 2), border_color, border_px)

        return circle_img, mask

    def _compose_frame(self, screen_bgr, cam_bgr, out_w, out_h, bubble_x, bubble_y, bubble_d):
        if self.include_screen_var.get() and screen_bgr is not None:
            src_h, src_w = screen_bgr.shape[:2]
            base = cv2.resize(screen_bgr, (out_w, out_h), interpolation=cv2.INTER_AREA)

            if cam_bgr is not None and src_w > 0 and src_h > 0:
                scale_x = out_w / float(src_w)
                scale_y = out_h / float(src_h)
                d_out = max(100, min(out_w // 4, int(round(bubble_d * min(scale_x, scale_y)))))
                x1 = int(round(bubble_x * scale_x))
                y1 = int(round(bubble_y * scale_y))

                x1 = max(0, min(out_w - d_out, x1))
                y1 = max(0, min(out_h - d_out, y1))
                x2 = x1 + d_out
                y2 = y1 + d_out

                circle_cam, mask = self._make_circular_cam_patch(
                    cam_bgr, diameter=d_out, border_color=(34, 197, 94), border_px=3
                )
                roi = base[y1:y2, x1:x2]
                inv_mask = cv2.bitwise_not(mask)
                bg_part = cv2.bitwise_and(roi, roi, mask=inv_mask)
                base[y1:y2, x1:x2] = cv2.add(bg_part, circle_cam)

            return base

        if cam_bgr is not None:
            return cv2.resize(cam_bgr, (out_w, out_h), interpolation=cv2.INTER_AREA)
        return np.zeros((out_h, out_w, 3), dtype=np.uint8)

    def _write_frame_to_disk(self, frame):
        with self.writer_lock:
            if self.video_writer is not None and self.video_writer.isOpened():
                self.video_writer.write(frame)
                self.written_frames += 1

    def _record_video_loop(self):
        interval = 1.0 / self.target_fps
        with mss.mss() as sct:
            monitor = sct.monitors[1]
            while self.recording:
                now = time.perf_counter()
                if self.last_perf_time is None:
                    self.last_perf_time = now

                if not self.paused:
                    self.active_seconds += now - self.last_perf_time
                    target_frame_count = max(1, int(round(self.active_seconds * self.target_fps)))

                    bubble_x, bubble_y, bubble_d = 1040, 500, 210
                    if self.bubble_win is not None and self.bubble_win.winfo_exists():
                        bubble_x = self.bubble_win.winfo_x()
                        bubble_y = self.bubble_win.winfo_y()
                        bubble_d = self.bubble_win.diameter

                    screen_bgr = None
                    if self.include_screen_var.get():
                        shot = np.array(sct.grab(monitor))
                        screen_bgr = cv2.cvtColor(shot, cv2.COLOR_BGRA2BGR)

                    composed = self._compose_frame(
                        screen_bgr,
                        self.latest_cam_frame,
                        self.out_w,
                        self.out_h,
                        bubble_x,
                        bubble_y,
                        bubble_d,
                    )

                    frames_to_write = max(1, min(3, target_frame_count - self.written_frames))
                    for _ in range(frames_to_write):
                        self._write_frame_to_disk(composed)

                self.last_perf_time = now
                elapsed = time.perf_counter() - now
                if interval - elapsed > 0:
                    time.sleep(interval - elapsed)

    def start_recording(self):
        if self.recording:
            return

        timestamp = int(time.time())
        self.temp_video_path = os.path.join(self.output_dir, f"temp_mrrf_vid_{timestamp}.avi")
        self.temp_audio_path = os.path.join(self.output_dir, f"temp_mrrf_aud_{timestamp}.wav")
        self.final_mp4_path = os.path.join(
            self.output_dir, f"mrrf_youtube_{timestamp}.mp4"
        )

        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        writer = cv2.VideoWriter(
            self.temp_video_path, fourcc, self.target_fps, (self.out_w, self.out_h)
        )
        if not writer.isOpened():
            messagebox.showerror("MRRF Studio — Recording Error", "Failed to open video writer.")
            return

        with self.writer_lock:
            self.video_writer = writer
            self.written_frames = 0

        self.active_seconds = 0.0
        self.last_perf_time = None
        self.audio_frames = []

        if self.include_mic_var.get():
            try:
                self.audio_stream = sd.InputStream(
                    samplerate=self.sample_rate,
                    channels=1,
                    dtype="int16",
                    callback=self._audio_callback,
                )
                self.audio_stream.start()
            except Exception as exc:
                messagebox.showwarning(
                    "Microphone Warning",
                    f"Could not access microphone ({exc}). Recording video only.",
                )
                self.audio_stream = None

        self.recording = True
        self.paused = False
        self._sync_button_states()
        self.status_lbl.config(text="Recording...")

        self.record_thread = threading.Thread(target=self._record_video_loop, daemon=True)
        self.record_thread.start()

    def pause_recording(self):
        if not self.recording or self.paused:
            return
        self.paused = True
        self._sync_button_states()
        self.status_lbl.config(text="Paused")

    def resume_recording(self):
        if not self.recording or not self.paused:
            return
        self.paused = False
        self.last_perf_time = time.perf_counter()
        self._sync_button_states()
        self.status_lbl.config(text="Recording...")

    def stop_recording(self):
        if not self.recording:
            return

        self.recording = False
        self.paused = False
        self.status_lbl.config(text="Exporting MP4...")
        self.root.update_idletasks()

        if self.record_thread is not None:
            self.record_thread.join(timeout=3.0)
            self.record_thread = None

        with self.writer_lock:
            if self.video_writer is not None:
                self.video_writer.release()
                self.video_writer = None
            has_frames = self.written_frames > 0

        has_audio = False
        if self.audio_stream is not None:
            self.audio_stream.stop()
            self.audio_stream.close()
            self.audio_stream = None

            if self.audio_frames and self.temp_audio_path:
                audio_data = np.concatenate(self.audio_frames, axis=0)
                write_wav(self.temp_audio_path, self.sample_rate, audio_data)
                has_audio = True

        success, err_msg = (
            (False, "No frames were recorded.")
            if not has_frames
            else self._build_youtube_mp4(has_audio)
        )

        for temp_file in (self.temp_video_path, self.temp_audio_path):
            if temp_file and os.path.exists(temp_file):
                try:
                    os.remove(temp_file)
                except OSError:
                    pass

        self._sync_button_states()

        if success:
            self.status_lbl.config(text="MP4 Ready!")
            messagebox.showinfo(
                "MRRF Studio — YouTube Video Ready!",
                f"Single MP4 file saved:\n{self.final_mp4_path}",
            )
        else:
            self.status_lbl.config(text="Export Failed")
            messagebox.showerror("MRRF Studio — Export Error", err_msg)

    def _build_youtube_mp4(self, has_audio):
        bundled_ffmpeg = self.resource_path("ffmpeg.exe")
        ffmpeg_bin = bundled_ffmpeg if os.path.exists(bundled_ffmpeg) else "ffmpeg"
        cmd = [ffmpeg_bin, "-y", "-fflags", "+genpts", "-i", self.temp_video_path]
        if has_audio and self.temp_audio_path and os.path.exists(self.temp_audio_path):
            cmd.extend(["-i", self.temp_audio_path])

        cmd.extend([
            "-r",
            str(self.target_fps),
            "-fps_mode",
            "cfr",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "fast",
            "-crf",
            "21",
        ])

        if has_audio and self.temp_audio_path and os.path.exists(self.temp_audio_path):
            cmd.extend(["-c:a", "aac", "-b:a", "192k"])

        cmd.extend(["-movflags", "+faststart", self.final_mp4_path])

        try:
            subprocess.run(
                cmd,
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            return True, ""
        except FileNotFoundError:
            return (
                False,
                "FFmpeg was not found. Install FFmpeg or place ffmpeg.exe next to mrrf_studio.py.",
            )
        except subprocess.CalledProcessError as exc:
            return False, f"FFmpeg failed: {exc.stderr.decode('utf-8', errors='ignore')[-300:]}"

    def release_resources(self):
        if self.after_id is not None:
            self.root.after_cancel(self.after_id)
            self.after_id = None

        self.recording = False
        self.paused = False
        if self.record_thread is not None:
            self.record_thread.join(timeout=2.0)
            self.record_thread = None

        with self.writer_lock:
            if self.video_writer is not None:
                try:
                    self.video_writer.release()
                except Exception:
                    pass
                self.video_writer = None

        if self.audio_stream is not None:
            try:
                self.audio_stream.stop()
                self.audio_stream.close()
            except Exception:
                pass
            self.audio_stream = None

        if self.cap is not None:
            if self.cap.isOpened():
                self.cap.release()
            self.cap = None

        if self.about_win is not None and self.about_win.winfo_exists():
            self.about_win.destroy()

        if self.bubble_win is not None and self.bubble_win.winfo_exists():
            self.bubble_win.destroy()

    def exit_app(self):
        self.release_resources()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = MRRFStudio(root)
    root.mainloop()
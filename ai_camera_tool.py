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
from PIL import Image, ImageTk
from scipy.io.wavfile import write as write_wav
import sounddevice as sd


class AICameraTool:

    def __init__(self, root):
        self.root = root
        self.root.title("Python AI Camera Tool")
        self.root.geometry("980x680")
        self.root.minsize(780, 540)
        self.root.configure(bg="#121826")
        self.root.protocol("WM_DELETE_WINDOW", self.exit_app)

        self.cap = None
        self.recording = False
        self.paused = False
        self.after_id = None

        self.latest_cam_frame = None
        self.last_raw_frame = None
        self.current_frame = None

        # Screen + Audio recording state
        self.screen_writer = None
        self.record_thread = None
        self.audio_frames = []
        self.audio_stream = None
        self.sample_rate = 44100
        self.temp_video_path = None
        self.temp_audio_path = None
        self.final_mp4_path = None

        self.face_cascade = self._load_face_cascade()

        self.output_dir = "captures"
        os.makedirs(self.output_dir, exist_ok=True)

        self.create_gui()

    def resource_path(self, relative_path):
        base_path = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
        return os.path.join(base_path, relative_path)

    def _load_face_cascade(self):
        if not hasattr(cv2, "CascadeClassifier"):
            return None

        cascade_dir = getattr(getattr(cv2, "data", None), "haarcascades", "")
        candidates = [
            os.path.join(cascade_dir, "haarcascade_frontalface_default.xml") if cascade_dir else "",
            self.resource_path("haarcascade_frontalface_default.xml"),
        ]
        for path in candidates:
            if path and os.path.exists(path):
                cascade = cv2.CascadeClassifier(path)
                if not cascade.empty():
                    return cascade
        return None

    def create_gui(self):
        main_frame = tk.Frame(self.root, bg="#121826", padx=16, pady=16)
        main_frame.pack(fill=tk.BOTH, expand=True)

        # Right side: Action buttons (packed first so it stays visible)
        controls_frame = tk.Frame(main_frame, bg="#1e293b", padx=14, pady=18, width=240)
        controls_frame.pack(side=tk.RIGHT, fill=tk.Y)
        controls_frame.pack_propagate(False)

        # Left side: Live video / face detection feed
        self.video_label = tk.Label(
            main_frame,
            text="Camera Off — Click 'Start Camera'",
            bg="#0b0f19",
            fg="#cbd5e1",
            font=("Segoe UI", 13),
        )
        self.video_label.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 16))

        self.include_screen_var = tk.BooleanVar(value=True)
        self.include_mic_var = tk.BooleanVar(value=True)

        tk.Checkbutton(
            controls_frame,
            text="Record Windows Screen",
            variable=self.include_screen_var,
            bg="#1e293b",
            fg="#e2e8f0",
            selectcolor="#0f172a",
            activebackground="#1e293b",
            activeforeground="#ffffff",
            font=("Segoe UI", 10),
        ).pack(anchor="w", pady=(0, 6))

        tk.Checkbutton(
            controls_frame,
            text="Record Microphone Voice",
            variable=self.include_mic_var,
            bg="#1e293b",
            fg="#e2e8f0",
            selectcolor="#0f172a",
            activebackground="#1e293b",
            activeforeground="#ffffff",
            font=("Segoe UI", 10),
        ).pack(anchor="w", pady=(0, 14))

        btn_opts = {
            "font": ("Segoe UI", 10, "bold"),
            "fg": "white",
            "bd": 0,
            "relief": tk.FLAT,
            "pady": 10,
            "cursor": "hand2",
        }

        self.btn_start = tk.Button(
            controls_frame,
            text="▶  Start Camera",
            bg="#16a34a",
            activebackground="#15803d",
            command=self.start_camera,
            **btn_opts,
        )
        self.btn_start.pack(fill=tk.X, pady=(0, 8))

        self.btn_capture = tk.Button(
            controls_frame,
            text="📷  Capture Photo",
            bg="#2563eb",
            activebackground="#1d4ed8",
            command=self.capture_photo,
            state=tk.DISABLED,
            **btn_opts,
        )
        self.btn_capture.pack(fill=tk.X, pady=(0, 8))

        self.btn_record = tk.Button(
            controls_frame,
            text="⏺  Start Recording",
            bg="#dc2626",
            activebackground="#b91c1c",
            command=self.start_recording,
            state=tk.DISABLED,
            **btn_opts,
        )
        self.btn_record.pack(fill=tk.X, pady=(0, 8))

        self.btn_pause = tk.Button(
            controls_frame,
            text="⏸  Pause Recording",
            bg="#d97706",
            activebackground="#b45309",
            command=self.pause_recording,
            state=tk.DISABLED,
            **btn_opts,
        )
        self.btn_pause.pack(fill=tk.X, pady=(0, 8))

        self.btn_resume = tk.Button(
            controls_frame,
            text="⏯  Resume Recording",
            bg="#0d9488",
            activebackground="#0f766e",
            command=self.resume_recording,
            state=tk.DISABLED,
            **btn_opts,
        )
        self.btn_resume.pack(fill=tk.X, pady=(0, 8))

        self.btn_stop_rec = tk.Button(
            controls_frame,
            text="⏹  Stop Recording",
            bg="#7c3aed",
            activebackground="#6d28d9",
            command=self.stop_recording,
            state=tk.DISABLED,
            **btn_opts,
        )
        self.btn_stop_rec.pack(fill=tk.X, pady=(0, 14))

        self.status_label = tk.Label(
            controls_frame,
            text="Status: Idle",
            bg="#1e293b",
            fg="#94a3b8",
            font=("Segoe UI", 9),
            wraplength=210,
            justify="left",
        )
        self.status_label.pack(anchor="w", pady=(0, 10))

        self.btn_exit = tk.Button(
            controls_frame,
            text="⇥  Exit",
            bg="#475569",
            activebackground="#334155",
            command=self.exit_app,
            **btn_opts,
        )
        self.btn_exit.pack(fill=tk.X, side=tk.BOTTOM)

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

        self.status_label.config(text="Status: Opening Camera...")
        self.root.update_idletasks()

        cap, cam_idx = self._open_camera_device()
        if cap is None:
            self.status_label.config(text="Status: Camera Error")
            messagebox.showerror(
                "Camera Error",
                "Unable to open webcam.\n\n"
                "Check:\n"
                "1. Windows Settings -> Privacy & security -> Camera is enabled for desktop apps.\n"
                "2. No other app (Zoom, Teams, browser, Camera app) is using the camera.",
            )
            return

        self.cap = cap
        self.btn_start.config(state=tk.DISABLED)
        self.btn_capture.config(state=tk.NORMAL)
        self.btn_record.config(state=tk.NORMAL)
        self.status_label.config(text=f"Status: Camera Ready (Cam {cam_idx})")
        self.update_frame()

    def update_frame(self):
        if self.cap is None or not self.cap.isOpened():
            return

        ret, frame = self.cap.read()
        if ret and frame is not None:
            self.last_raw_frame = frame.copy()
            display_frame = frame.copy()

            if self.face_cascade is not None:
                gray = cv2.cvtColor(display_frame, cv2.COLOR_BGR2GRAY)
                faces = self.face_cascade.detectMultiScale(
                    gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
                )
                for (x, y, w, h) in faces:
                    cv2.rectangle(display_frame, (x, y), (x + w, y + h), (0, 255, 0), 3)

            self.latest_cam_frame = display_frame.copy()
            self.current_frame = display_frame.copy()

            label_w = max(self.video_label.winfo_width(), 320)
            label_h = max(self.video_label.winfo_height(), 240)
            resized = cv2.resize(display_frame, (label_w, label_h))
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            img = ImageTk.PhotoImage(Image.fromarray(rgb))

            self.video_label.config(image=img, text="")
            self.video_label.image = img

        self.after_id = self.root.after(15, self.update_frame)

    def capture_photo(self):
        frame_to_save = (
            self.last_raw_frame
            if self.last_raw_frame is not None
            else self.current_frame
        )
        if frame_to_save is None:
            messagebox.showwarning("No Frame", "No camera frame available to capture.")
            return

        filename = os.path.join(self.output_dir, f"photo_{int(time.time())}.png")
        cv2.imwrite(filename, frame_to_save)
        messagebox.showinfo("Photo Saved!", "Image saved successfully!")

    def _audio_callback(self, indata, frames, time_info, status):
        if self.recording and not self.paused:
            self.audio_frames.append(indata.copy())

    def _make_circular_webcam(self, cam_frame, diameter=220, border_color=(0, 255, 0), border_thickness=3):
        square = cv2.resize(cam_frame, (diameter, diameter), interpolation=cv2.INTER_AREA)
        radius = diameter // 2
        center = (radius, radius)

        mask = np.zeros((diameter, diameter), dtype=np.uint8)
        cv2.circle(mask, center, radius, 255, -1)

        circular_cam = cv2.bitwise_and(square, square, mask=mask)
        if border_thickness > 0:
            cv2.circle(
                circular_cam,
                center,
                max(1, radius - border_thickness // 2),
                border_color,
                border_thickness,
            )

        return circular_cam, mask

    def _record_video_loop(self, out_w, out_h, fps):
        interval = 1.0 / fps
        with mss.mss() as sct:
            monitor = sct.monitors[1]
            while self.recording:
                loop_start = time.time()

                if not self.paused:
                    if self.include_screen_var.get():
                        shot = np.array(sct.grab(monitor))
                        base = cv2.cvtColor(shot, cv2.COLOR_BGRA2BGR)
                        base = cv2.resize(base, (out_w, out_h))

                        if self.latest_cam_frame is not None:
                            diameter = max(180, min(out_w, out_h) // 5)
                            margin = 24
                            circle_cam, mask = self._make_circular_webcam(
                                self.latest_cam_frame,
                                diameter=diameter,
                                border_color=(0, 255, 0),
                                border_thickness=3,
                            )

                            y1 = out_h - diameter - margin
                            y2 = y1 + diameter
                            x1 = out_w - diameter - margin
                            x2 = x1 + diameter

                            roi = base[y1:y2, x1:x2]
                            inv_mask = cv2.bitwise_not(mask)
                            bg_part = cv2.bitwise_and(roi, roi, mask=inv_mask)
                            base[y1:y2, x1:x2] = cv2.add(bg_part, circle_cam)
                    else:
                        if self.latest_cam_frame is not None:
                            base = cv2.resize(self.latest_cam_frame, (out_w, out_h))
                        else:
                            base = np.zeros((out_h, out_w, 3), dtype=np.uint8)

                    if self.screen_writer is not None:
                        self.screen_writer.write(base)

                elapsed = time.time() - loop_start
                sleep_time = interval - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)

    def start_recording(self):
        if self.recording:
            return

        timestamp = int(time.time())
        self.temp_video_path = os.path.join(self.output_dir, f"temp_video_{timestamp}.avi")
        self.temp_audio_path = os.path.join(self.output_dir, f"temp_audio_{timestamp}.wav")
        self.final_mp4_path = os.path.join(
            self.output_dir, f"youtube_recording_{timestamp}.mp4"
        )

        out_w, out_h, fps = 1920, 1080, 20.0
        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        self.screen_writer = cv2.VideoWriter(
            self.temp_video_path, fourcc, fps, (out_w, out_h)
        )
        if not self.screen_writer.isOpened():
            messagebox.showerror("Recording Error", "Failed to start video writer.")
            self.screen_writer = None
            return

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
                    f"Could not start microphone ({exc}). Recording video only.",
                )
                self.audio_stream = None

        self.recording = True
        self.paused = False
        self.btn_record.config(state=tk.DISABLED)
        self.btn_pause.config(state=tk.NORMAL)
        self.btn_resume.config(state=tk.DISABLED)
        self.btn_stop_rec.config(state=tk.NORMAL)
        self.status_label.config(text="Status: Recording...")

        self.record_thread = threading.Thread(
            target=self._record_video_loop, args=(out_w, out_h, fps), daemon=True
        )
        self.record_thread.start()

    def pause_recording(self):
        if not self.recording or self.paused:
            return

        self.paused = True
        self.btn_pause.config(state=tk.DISABLED)
        self.btn_resume.config(state=tk.NORMAL)
        self.status_label.config(text="Status: Recording Paused")

    def resume_recording(self):
        if not self.recording or not self.paused:
            return

        self.paused = False
        self.btn_pause.config(state=tk.NORMAL)
        self.btn_resume.config(state=tk.DISABLED)
        self.status_label.config(text="Status: Recording...")

    def stop_recording(self):
        if not self.recording:
            return

        self.recording = False
        self.paused = False
        self.status_label.config(text="Status: Muxing MP4 for YouTube...")
        self.root.update_idletasks()

        if self.record_thread is not None:
            self.record_thread.join(timeout=3.0)
            self.record_thread = None

        if self.screen_writer is not None:
            self.screen_writer.release()
            self.screen_writer = None

        has_audio = False
        if self.audio_stream is not None:
            self.audio_stream.stop()
            self.audio_stream.close()
            self.audio_stream = None

            if self.audio_frames and self.temp_audio_path:
                audio_data = np.concatenate(self.audio_frames, axis=0)
                write_wav(self.temp_audio_path, self.sample_rate, audio_data)
                has_audio = True

        success, err_msg = self._build_youtube_mp4(has_audio)

        for temp_file in (self.temp_video_path, self.temp_audio_path):
            if temp_file and os.path.exists(temp_file):
                try:
                    os.remove(temp_file)
                except OSError:
                    pass

        self.btn_record.config(state=tk.NORMAL)
        self.btn_pause.config(state=tk.DISABLED)
        self.btn_resume.config(state=tk.DISABLED)
        self.btn_stop_rec.config(state=tk.DISABLED)

        if success:
            self.status_label.config(text="Status: MP4 Ready for YouTube")
            messagebox.showinfo(
                "YouTube Video Ready!",
                f"Saved single MP4 file:\n{self.final_mp4_path}",
            )
        else:
            self.status_label.config(text="Status: Export Failed")
            messagebox.showerror("Export Error", err_msg)

    def _build_youtube_mp4(self, has_audio):
        bundled_ffmpeg = self.resource_path("ffmpeg.exe")
        ffmpeg_bin = bundled_ffmpeg if os.path.exists(bundled_ffmpeg) else "ffmpeg"
        cmd = [ffmpeg_bin, "-y", "-i", self.temp_video_path]
        if has_audio and self.temp_audio_path and os.path.exists(self.temp_audio_path):
            cmd.extend(["-i", self.temp_audio_path])

        cmd.extend([
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "fast",
            "-crf",
            "20",
        ])

        if has_audio and self.temp_audio_path and os.path.exists(self.temp_audio_path):
            cmd.extend(["-c:a", "aac", "-b:a", "192k", "-shortest"])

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
                "FFmpeg was not found in your Windows PATH or bundled with the app. Install FFmpeg to merge video and voice into a YouTube MP4.",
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

        if self.screen_writer is not None:
            self.screen_writer.release()
            self.screen_writer = None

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

    def exit_app(self):
        self.release_resources()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = AICameraTool(root)
    root.mainloop()
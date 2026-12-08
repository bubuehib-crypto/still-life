import math, os, random, sys, traceback

# Windowed exes have no console; libraries that print progress would crash.
if sys.stdout is None:
    sys.stdout = open(os.devnull, 'w')
if sys.stderr is None:
    sys.stderr = open(os.devnull, 'w')

from PIL import Image
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (QApplication, QFileDialog, QHBoxLayout, QLabel,
                               QPushButton, QSlider, QVBoxLayout, QWidget)

MODEL = "stabilityai/sd-turbo"   # small, fast, runs on ~4 GB GPUs
_pipe = None


def get_pipe(say):
    global _pipe
    if _pipe is None:
        import torch
        from diffusers import AutoPipelineForImage2Image
        say("Loading model (first run downloads about 2 GB)...")
        cuda = torch.cuda.is_available()
        kw = dict(torch_dtype=torch.float16, variant="fp16") if cuda else {}
        p = AutoPipelineForImage2Image.from_pretrained(MODEL, **kw)
        p = p.to("cuda" if cuda else "cpu")
        p.enable_attention_slicing()
        try:
            p.enable_vae_tiling()
        except Exception:
            pass
        _pipe = p
    return _pipe


def reconstruct(img, weirdness, say):
    import torch
    pipe = get_pipe(say)
    w, h = img.size
    k = 512 / max(w, h)
    w, h = max(64, int(w * k) // 8 * 8), max(64, int(h * k) // 8 * 8)
    img = img.convert("RGB").resize((w, h), Image.LANCZOS)

    s = max(0.02, min(1.0, weirdness / 100))
    steps = min(20, math.ceil(1 / s))
    s = min(1.0, max(s, 1 / steps + 1e-3))      # SD-Turbo needs strength * steps >= 1
    say(f"Generating ({steps} steps, strength {s:.2f})...")
    gen = torch.Generator(device=pipe.device.type).manual_seed(random.randint(0, 2**31 - 1))
    out = pipe(prompt="a detailed still life painting", image=img, strength=s,
               num_inference_steps=steps, guidance_scale=0.0, generator=gen).images[0]
    return out


class Worker(QThread):
    done = Signal(object)
    failed = Signal(str)
    status = Signal(str)

    def __init__(self, img, weirdness):
        super().__init__()
        self.img, self.weirdness = img, weirdness

    def run(self):
        try:
            self.done.emit(reconstruct(self.img, self.weirdness, self.status.emit))
        except Exception:
            self.failed.emit(traceback.format_exc())


class Panel(QLabel):
    def __init__(self, placeholder):
        super().__init__(placeholder)
        self.pix = None
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(280, 280)
        self.setStyleSheet("background:#2b2d31;border:6px solid #f2f2f2;color:#9aa0a6;")

    def set_image(self, img):
        rgb = img.convert("RGB")
        q = QImage(rgb.tobytes(), rgb.width, rgb.height, rgb.width * 3, QImage.Format_RGB888).copy()
        self.pix = QPixmap.fromImage(q)
        self._fit()

    def _fit(self):
        if self.pix:
            self.setPixmap(self.pix.scaled(max(1, self.width() - 16), max(1, self.height() - 16),
                                           Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._fit()


class Main(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Still Life")
        self.resize(1100, 640)
        self.src = None
        self.result = None
        self.worker = None
        self.setStyleSheet("""
            QWidget{background:#1e1f22;color:#e6e6e6;font-size:13px}
            QPushButton{background:#3a3c41;border:0;padding:8px 16px;border-radius:4px}
            QPushButton:disabled{color:#777}
            QPushButton#gen{background:#f5c518;color:#111;font-weight:bold}
            QSlider::groove:horizontal{height:4px;background:#444}
            QSlider::handle:horizontal{background:#f2f2f2;width:14px;margin:-6px 0;border-radius:7px}
            QSlider::sub-page:horizontal{background:#f5c518}
        """)
        self.orig = Panel("Open an image to begin")
        self.recon = Panel("Your reconstruction will appear here")
        self.open_btn = QPushButton("Open image...")
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(1, 100)
        self.slider.setValue(30)
        self.pct = QLabel("30%")
        self.gen = QPushButton("Generate")
        self.gen.setObjectName("gen")
        self.save = QPushButton("Save result")
        self.save.setEnabled(False)
        self.status = QLabel("Open an image, set the weirdness and press Generate.")

        top = QHBoxLayout()
        top.addStretch()
        top.addWidget(self.open_btn)
        panels = QHBoxLayout()
        for title, p in (("Original", self.orig), ("Reconstruction", self.recon)):
            col = QVBoxLayout()
            col.addWidget(p, 1)
            lab = QLabel(title)
            lab.setAlignment(Qt.AlignCenter)
            col.addWidget(lab)
            panels.addLayout(col, 1)
        ctl = QHBoxLayout()
        ctl.addWidget(QLabel("Weirdness"))
        ctl.addWidget(self.slider, 1)
        ctl.addWidget(self.pct)
        ctl.addWidget(self.gen)
        ctl.addWidget(self.save)
        root = QVBoxLayout(self)
        root.addLayout(top)
        root.addLayout(panels, 1)
        root.addLayout(ctl)
        root.addWidget(self.status)

        self.open_btn.clicked.connect(self.open_image)
        self.slider.valueChanged.connect(lambda v: self.pct.setText(f"{v}%"))
        self.gen.clicked.connect(self.generate)
        self.save.clicked.connect(self.save_result)

    def open_image(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open image", "", "Images (*.png *.jpg *.jpeg *.webp *.bmp)")
        if path:
            try:
                self.src = Image.open(path)
                self.src.load()
            except Exception as e:
                self.status.setText(f"Could not open image: {e}")
                return
            self.orig.set_image(self.src)
            self.status.setText(f"{path.split('/')[-1]} loaded. Set the weirdness and press Generate.")

    def generate(self):
        if self.src is None:
            self.status.setText("Open an image first.")
            return
        for b in (self.gen, self.open_btn, self.save, self.slider):
            b.setEnabled(False)
        self.worker = Worker(self.src, self.slider.value())
        self.worker.status.connect(self.status.setText)
        self.worker.done.connect(self.on_done)
        self.worker.failed.connect(self.on_fail)
        self.worker.start()

    def _unlock(self):
        for b in (self.gen, self.open_btn, self.slider):
            b.setEnabled(True)

    def on_done(self, img):
        self.result = img
        self.recon.set_image(img)
        self._unlock()
        self.save.setEnabled(True)
        self.status.setText("Done. Generate again for a new take, or save it.")

    def on_fail(self, tb):
        self._unlock()
        self.status.setText("Error: " + tb.strip().splitlines()[-1])
        print(tb)

    def save_result(self):
        if self.result is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save result", "still_life.png", "PNG (*.png);;JPEG (*.jpg)")
        if path:
            self.result.save(path)
            self.status.setText(f"Saved to {path}")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    w = Main()
    w.show()
    sys.exit(app.exec())

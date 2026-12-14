"""Model registry: loads the trained checkpoints ONCE and serves predictions.

Used by api/app.py (FastAPI, which also serves frontend/web) and realtime/webcam_client.py.
"""
from __future__ import annotations

import threading
import time

import cv2
import numpy as np
import torch
from PIL import Image

from food_utils import (ARCHS, MODELS_DIR, GradCAM, best_model_name, build_model, denormalize,
                        get_eval_transform, overlay_cam)


class ModelRegistry:
    def __init__(self, models_dir=MODELS_DIR, device: str | None = None):
        self.models_dir = models_dir
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.models: dict[str, torch.nn.Module] = {}
        self.classes: list[str] = []
        self.transform = get_eval_transform()
        # Grad-CAM registers hooks on the shared model; the lock keeps /predict and /explain from interfering
        self._lock = threading.RLock()

    # ---- loading ---------------------------------------------------------
    def load(self, arch: str) -> None:
        ckpt = torch.load(self.models_dir / f"{arch}.pt", map_location=self.device)
        model = build_model(arch, len(ckpt["classes"]), pretrained=False)
        model.load_state_dict(ckpt["state_dict"])
        self.models[arch] = model.to(self.device).eval()
        self.classes = ckpt["classes"]

    def load_all(self) -> list[str]:
        for arch in ARCHS:
            if (self.models_dir / f"{arch}.pt").exists():
                self.load(arch)
        return self.available

    @property
    def available(self) -> list[str]:
        return list(self.models)

    @property
    def default_model(self) -> str | None:
        return best_model_name(self.available) or (self.available[0] if self.available else None)

    # ---- prediction ------------------------------------------------------
    def _tensor(self, image: Image.Image) -> torch.Tensor:
        return self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)

    @torch.inference_mode()
    def predict_probs(self, name: str, image: Image.Image) -> np.ndarray:
        with self._lock:
            return self.models[name](self._tensor(image)).float().softmax(1)[0].cpu().numpy()

    def predict(self, name: str, image: Image.Image, topk: int = 3) -> tuple[list[dict], float]:
        t = time.perf_counter()
        probs = self.predict_probs(name, image)
        ms = (time.perf_counter() - t) * 1000
        top = probs.argsort()[::-1][:topk]
        return [{"label": self.classes[i], "confidence": round(float(probs[i]), 4)} for i in top], ms

    def gradcam_overlay(self, name: str, image: Image.Image) -> np.ndarray:
        x = self._tensor(image)
        with self._lock:
            cam = GradCAM(self.models[name], name)
            try:
                heat, _, _ = cam(x)
            finally:
                cam.close()
        return overlay_cam(denormalize(x[0]), heat)

    def gradcam_image(self, name: str, image: Image.Image, max_side: int = 512, alpha: float = 0.7):
        """Grad-CAM for the predicted class, blended onto the ORIGINAL photo (same aspect ratio) for display.

        The heat is blended pixel by pixel (strong heat = strong colour, no heat = the original photo).
        Returns (rgb_uint8_array, predicted_label, confidence).
        """
        image = image.convert("RGB")
        x = self._tensor(image)
        with self._lock:
            cam = GradCAM(self.models[name], name)
            try:
                heat, idx, probs = cam(x)
            finally:
                cam.close()
        w, h = image.size
        scale = max_side / max(w, h)
        size = (max(1, round(w * scale)), max(1, round(h * scale)))
        base = np.asarray(image.resize(size, Image.BILINEAR), dtype=np.float32)
        heat = np.clip(cv2.resize(heat.astype(np.float32), size, interpolation=cv2.INTER_CUBIC), 0.0, 1.0)
        color = cv2.applyColorMap(np.uint8(255 * heat), cv2.COLORMAP_JET)[:, :, ::-1].astype(np.float32)
        a = (alpha * heat)[..., None]
        out = np.uint8(np.clip((1 - a) * base + a * color, 0, 255))
        return out, self.classes[idx], float(probs[idx])

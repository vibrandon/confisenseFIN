"""
Visual model loader and single-frame prediction utilities.

Requirements implemented per spec:
 - get_device(): prefer mps, then cuda, else cpu
 - load_visual_model(): MobileNetV3-Small (2 classes) with weights, eval(), move to device
 - load_temperature(): read temperature scaling T from JSON, default to 1.0 if missing
 - get_preprocess(): grayscale->3ch, resize 160x160, to tensor, ImageNet normalize
 - predict_confidence_prob(): preprocess, forward, apply temperature scaling, softmax, return P(confident)

Notes:
 - We attempt to construct the model via `timm` first to match training; if unavailable,
   we fall back to torchvision's MobileNetV3-Small. Loading uses strict=False to be robust
   across minor key mismatches between implementations.
 - We try the canonical artifact path and also fall back to the v1 path if needed, without
   modifying artifacts on disk.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable
import json

import torch
import torch.nn.functional as F
from typing import TYPE_CHECKING
if TYPE_CHECKING:  # avoid hard dependency at import time
    from PIL import Image  # type: ignore


ARTIFACT_DIR_PRIMARY = Path("api/models/visual/artifacts_visual")
ARTIFACT_DIR_FALLBACK = Path("api/models/visual/v1/artifacts_visual")
WEIGHTS_NAME = "mnv3_small_best.pt"
TEMP_NAME = "temperature.json"


def get_device() -> str:
    """Return best available device: 'mps' > 'cuda' > 'cpu'."""
    # Apple Silicon / Metal Performance Shaders
    try:
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    # NVIDIA CUDA
    try:
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


def _resolve_artifact_path(filename: str) -> Path:
    p = ARTIFACT_DIR_PRIMARY / filename
    if p.exists():
        return p
    fb = ARTIFACT_DIR_FALLBACK / filename
    return fb


def load_visual_model() -> torch.nn.Module:
    """Load MobileNetV3-Small model (2 classes) and weights, set eval, move to device.

    Tries `timm` (mobilenetv3_small_100) first to match training in the notebook; if not
    available, uses torchvision's mobilenet_v3_small.
    """
    device = get_device()

    model = None
    # Try timm for maximum key compatibility with training artifacts
    try:
        import timm  # type: ignore

        model = timm.create_model("mobilenetv3_small_100", pretrained=False, num_classes=2)
        model_name = "mobilenetv3_small_100"
    except Exception:
        model = None
        model_name = "mobilenet_v3_small"

    if model is None:
        # Fallback to torchvision
        try:
            from torchvision.models import mobilenet_v3_small  # type: ignore

            model = mobilenet_v3_small(num_classes=2)
        except Exception as e:
            raise RuntimeError(
                "Neither timm nor torchvision is available to construct MobileNetV3-Small"
            ) from e

    # Load weights
    weights_path = _resolve_artifact_path(WEIGHTS_NAME)
    if not weights_path.exists():
        raise FileNotFoundError(
            f"Visual model weights not found at {weights_path}. Place '{WEIGHTS_NAME}' under 'api/models/visual/artifacts_visual'"
        )

    state = torch.load(str(weights_path), map_location="cpu")
    # Allow non-strict in case of minor head naming differences between impls
    missing, unexpected = [], []
    try:
        load_res = model.load_state_dict(state, strict=False)
        missing = list(getattr(load_res, "missing_keys", []))
        unexpected = list(getattr(load_res, "unexpected_keys", []))
    except Exception:
        # Some checkpoints saved as {'state_dict': ...}
        if isinstance(state, dict) and "state_dict" in state:
            load_res = model.load_state_dict(state["state_dict"], strict=False)
            missing = list(getattr(load_res, "missing_keys", []))
            unexpected = list(getattr(load_res, "unexpected_keys", []))
        else:
            raise

    # Move and eval
    model.to(torch.device(device))
    model.eval()
    # Attach a hint for downstream reporting
    setattr(model, "_vis_model_name", "mobilenetv3_small_100")
    setattr(model, "_vis_device", device)
    setattr(model, "_vis_missing_keys", missing)
    setattr(model, "_vis_unexpected_keys", unexpected)
    return model


def load_temperature() -> float:
    """Load temperature scaling value T from JSON; defaults to 1.0 if missing.

    Accepts formats like {"T": 1.5} or {"temperature": 1.5}. If the file is not present
    under the primary or fallback artifact directory, returns 1.0.
    """
    temp_path = _resolve_artifact_path(TEMP_NAME)
    if not temp_path.exists():
        return 1.0
    try:
        txt = temp_path.read_text().strip()
        # Try JSON first
        try:
            obj = json.loads(txt)
            if isinstance(obj, dict):
                for k in ("T", "temperature", "temp"):
                    if k in obj:
                        return float(obj[k])
            # If array or scalar JSON
            return float(obj)  # type: ignore[arg-type]
        except json.JSONDecodeError:
            # Try plain float in text
            return float(txt)
    except Exception:
        return 1.0


def get_preprocess(img_size: int = 160) -> Callable[["Image.Image"], torch.Tensor]:
    """Return a preprocessing callable that matches training:
      - grayscale to 3 channels
      - resize to (img_size, img_size)
      - convert to float tensor in [0,1]
      - normalize by ImageNet mean/std

    Implemented without a hard dependency on torchvision.transforms.
    """
    imagenet_mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
    imagenet_std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]

    def _pre(pil_img: "Image.Image") -> torch.Tensor:
        # Import PIL lazily to avoid import-time hard dependency
        from PIL import Image  # type: ignore
        # Convert to L (grayscale), then to RGB-equivalent by repeating channels
        g = pil_img.convert("L")
        # Resize with high-quality resampling
        g = g.resize((img_size, img_size), resample=Image.BILINEAR)
        # To tensor HWC -> CHW in [0,1]
        arr = torch.frombuffer(g.tobytes(), dtype=torch.uint8)
        arr = arr.view(img_size, img_size).to(torch.float32) / 255.0
        # Repeat to 3 channels
        x = arr.unsqueeze(0).repeat(3, 1, 1)
        # Normalize per ImageNet
        x = (x - imagenet_mean) / imagenet_std
        return x

    return _pre


def predict_confidence_prob(
    model: torch.nn.Module, T: float, pil_img: "Image.Image", device: str
) -> float:
    """Run a forward pass and return probability of the 'confident' class.

    Assumes index 1 corresponds to the 'confident' class in training.
    """
    preprocess = get_preprocess(img_size=160)
    x = preprocess(pil_img).unsqueeze(0)  # [1,3,160,160]
    x = x.to(torch.device(device))
    with torch.no_grad():
        logits = model(x)
        # Temperature scaling
        logits = logits / float(max(T, 1e-6))
        probs = F.softmax(logits, dim=1)
        # Class index 1 -> 'confident'
        p_confident = float(probs[0, 1].item())
    return p_confident

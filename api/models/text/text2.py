"""
Text confidence model loader and per-sentence scoring.

Loads the MiniLM encoder and a logistic-regression classifier at import time.
Provides `predict_confidence_0_to_1` to score sentences in batches.
"""

from __future__ import annotations

import json
import os
from collections import OrderedDict
from typing import Dict, List

import joblib

# Import sentence-transformers lazily-but-once with a clear error if unavailable
try:
    from sentence_transformers import SentenceTransformer  # type: ignore
except Exception as e:  # pragma: no cover - surfaced at runtime if missing
    raise RuntimeError(
        "sentence-transformers is required: pip install sentence-transformers"
    ) from e


# ----------------------------
# Helpers and configuration
# ----------------------------

def _normalise_label(label: str) -> str:
    """Map dataset-specific labels to canonical output labels."""
    l = str(label).strip().lower()
    if l == "kinda confident":
        return "neutral"
    return label if l in {"confident", "neutral", "not confident"} else label


def _detect_model_dir() -> str:
    """Select model directory: env var first, then common fallbacks.

    Defaults prefer repo path if present to avoid env configuration.
    """
    env_dir = os.getenv("TEXT_MODEL_DIR")
    candidates = [env_dir] if env_dir else []
    # Repo-local default used in this project
    candidates.append(os.path.join(os.path.dirname(__file__), "text_confidence_2_minilm"))
    # Generic default from spec
    candidates.append("artifacts_text_confidence_minilm")

    for d in candidates:
        if d and os.path.isdir(d):
            return d
    # None found
    raise FileNotFoundError(
        "Text confidence model directory not found. Set TEXT_MODEL_DIR or place files under 'api/models/text/text_confidence_2_minilm' or 'artifacts_text_confidence_minilm'."
    )


def load_text_confidence_model(model_dir: str | None = None) -> Dict[str, object]:
    """Load encoder, classifier, and metadata.

    Returns a dict with keys: encoder, classifier, classes_in_id_order, centre_vec.
    """
    md = model_dir or _detect_model_dir()

    # Labels: build classes list in numeric id order
    labels_path = os.path.join(md, "labels.json")
    if not os.path.exists(labels_path):
        raise FileNotFoundError(f"labels.json not found in {md}")
    with open(labels_path, "r", encoding="utf-8") as f:
        labels_json = json.load(f)
    id2label = labels_json.get("id2label") or {}
    if not id2label:
        raise ValueError("labels.json missing id2label")

    # Ensure numeric sort by id keys
    try:
        id_keys_sorted = sorted(id2label.keys(), key=lambda x: int(x))
    except Exception:
        # Fallback: sort as-is
        id_keys_sorted = sorted(id2label.keys())

    classes_in_id_order: List[str] = []
    for k in id_keys_sorted:
        classes_in_id_order.append(_normalise_label(str(id2label[k])))

    # Centres: build vector in the same order
    centres_path = os.path.join(md, "centres.json")
    if not os.path.exists(centres_path):
        raise FileNotFoundError(f"centres.json not found in {md}")
    with open(centres_path, "r", encoding="utf-8") as f:
        centres_json = json.load(f)
    # Normalise keys in centres mapping
    centres_map = { _normalise_label(k): float(v) for k, v in centres_json.items() }
    centre_vec = [float(centres_map.get(lbl, 0.0)) for lbl in classes_in_id_order]

    # Classifier: allow env override; prefer V2 if present
    def _resolve_classifier_path(base_dir: str) -> str:
        env_path = os.getenv("TEXT_CLASSIFIER_FILE")
        if env_path:
            # If relative, resolve inside model_dir; if absolute, use as-is
            cand = env_path if os.path.isabs(env_path) else os.path.join(base_dir, env_path)
            if os.path.exists(cand):
                return cand
        # Preferred new filename
        cand_v2 = os.path.join(base_dir, "minilm_logregV2.joblib")
        if os.path.exists(cand_v2):
            return cand_v2
        # Legacy filename fallback
        cand_v1 = os.path.join(base_dir, "minilm_logreg.joblib")
        if os.path.exists(cand_v1):
            return cand_v1
        raise FileNotFoundError(
            f"Classifier file not found in {base_dir}. Expected 'minilm_logregV2.joblib' or 'minilm_logreg.joblib' (or set TEXT_CLASSIFIER_FILE)."
        )

    clf_path = _resolve_classifier_path(md)
    classifier = joblib.load(clf_path)

    # Encoder
    encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    return {
        "encoder": encoder,
        "classifier": classifier,
        "classes_in_id_order": classes_in_id_order,
        "centre_vec": centre_vec,
    }


# ----------------------------
# Module singletons (load once)
# ----------------------------

_MODEL = load_text_confidence_model()
_ENCODER: SentenceTransformer = _MODEL["encoder"]  # type: ignore
_CLASSIFIER = _MODEL["classifier"]
_CLASSES_IN_ID_ORDER: List[str] = list(_MODEL["classes_in_id_order"])  # type: ignore
_CENTRE_VEC: List[float] = list(_MODEL["centre_vec"])  # type: ignore


def predict_confidence_0_to_1(sentences: List[str], batch_size: int = 64) -> List[Dict[str, object]]:
    """Score sentences with probability-weighted expected value against centre vector.

    Returns one dict per sentence: { sentence, label, score_0_1, probs }
    """
    items: List[Dict[str, object]] = []
    sents = [str(s).strip() for s in sentences if str(s).strip()]
    if not sents:
        return items

    # Embed (normalised) and predict probabilities
    emb = _ENCODER.encode(
        sents,
        batch_size=int(batch_size) if batch_size else 64,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    import numpy as np  # local import to keep module load light

    proba = _CLASSIFIER.predict_proba(emb)

    # Align classifier class axis to our id order [0,1,2,...]
    clf_classes = list(getattr(_CLASSIFIER, "classes_", []))
    # Map from class value -> column index
    idx_by_class = {int(c): i for i, c in enumerate(clf_classes)}
    desired_ids = list(range(len(_CLASSES_IN_ID_ORDER)))
    col_indices = [idx_by_class.get(cid, None) for cid in desired_ids]
    if any(i is None for i in col_indices):
        # Fallback: assume already in the correct order
        aligned = proba
    else:
        aligned = proba[:, [int(i) for i in col_indices]]

    centre = np.asarray(_CENTRE_VEC, dtype=float).reshape(1, -1)
    expected = (aligned * centre).sum(axis=1)
    expected = np.clip(expected, 0.0, 1.0)

    for i, sent in enumerate(sents):
        probs_row = aligned[i]
        # Build ordered probability mapping in our label order
        probs_map = OrderedDict()
        for lbl, p in zip(_CLASSES_IN_ID_ORDER, probs_row.tolist()):
            # Round for readability whilst keeping float type
            probs_map[lbl] = float(round(float(p), 3))

        # Predicted label is argmax in our aligned order
        pred_idx = int(np.argmax(probs_row))
        pred_label = _CLASSES_IN_ID_ORDER[pred_idx]
        score = float(round(float(expected[i]), 3))

        items.append(
            {
                "sentence": sent,
                "label": pred_label,
                "score_0_1": score,
                "probs": probs_map,
            }
        )

    return items


__all__ = [
    "load_text_confidence_model",
    "predict_confidence_0_to_1",
]

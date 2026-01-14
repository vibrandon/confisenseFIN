# api/audio/understandability.py
from typing import List, Dict, Any, Optional
import numpy as np

STOPWORDS = {
    "the","a","an","and","or","but","if","so","to","of","in","on","for","with",
    "at","by","it","is","are","was","were","be","been","being","that","this",
    "i","you","he","she","we","they","um","uh","er","ah","like","well","so"
}

def _duration_ms(w): 
    try: 
        return max(0, int(w.get("end", 0)) - int(w.get("start", 0)))
    except Exception: 
        return 0

def compute_understandability(
    words: List[Dict[str, Any]],
    speaker: Optional[str] = None,
    drop_stopwords: bool = False,
    trim: float = 0.1  # 10 percent trimmed mean for robustness
) -> Dict[str, Any]:
    if not words:
        return {"understandability_0_10": 0, "details": {"words": 0}}

    # Filter by speaker if provided
    ws = [w for w in words if (speaker is None or w.get("speaker") == speaker)]
    if not ws:
        return {"understandability_0_10": 0, "details": {"words": 0, "note": "no words for target speaker"}}

    # Build confidence vector and weights
    confs, durs, kept = [], [], 0
    for w in ws:
        c = w.get("confidence", None)
        t = w.get("text", "") or ""
        if c is None: 
            continue
        if drop_stopwords and t.lower() in STOPWORDS:
            continue
        confs.append(float(max(0.0, min(1.0, c))))
        durs.append(float(max(1.0, _duration_ms(w))))  # at least 1 ms to avoid zero weight
        kept += 1

    if kept < 3:  # guard for very short clips
        avg = float(np.mean(confs)) if confs else 0.0
    else:
        confs = np.array(confs); durs = np.array(durs)
        # Duration-weighted scores
        scores = np.repeat(confs, repeats=np.clip((durs / durs.mean()).round().astype(int), 1, 10))
        # Trim outliers
        scores.sort()
        n = len(scores); k = int(n * trim)
        core = scores[k:n-k] if n > 2*k else scores
        avg = float(core.mean()) if core.size else 0.0

    # Map to 0–10. Keep it simple and transparent.
    understandability_0_10 = int(round(10 * avg))

    # Extras for debugging or UI captions
    low_conf_ratio = float(np.mean(np.array(confs) < 0.8)) if confs else 1.0
    coverage_ms = (ws[-1].get("end", 0) - ws[0].get("start", 0)) if ws else 0

    return {
        "understandability_0_10": understandability_0_10,
        "details": {
            "avg_confidence": round(avg, 3),
            "low_conf_ratio": round(low_conf_ratio, 3),
            "words": kept,
            "coverage_ms": int(coverage_ms)
        }
    }

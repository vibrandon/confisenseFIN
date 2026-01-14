"""
Text analysis/transcription module exports.

Provides thin wrappers around provider helpers in `api/models/text/text1.py`.
Exposes high-level functions used by the Flask routes:

- create_transcription_job(input_path, simulate=False)
- get_transcription_status(job_id)
"""

from __future__ import annotations

import os
import uuid
from typing import Dict, Optional

from api.models.text.text1 import (
    aa_upload_file,
    aa_start_transcript,
    aa_get_transcript,
    make_mock_completed_payload,
)


# In-memory mock job store for offline/dev
MOCK_JOBS: dict[str, dict] = {}


def create_transcription_job(input_path: str, simulate: bool = False) -> Dict[str, str]:
    """Start a transcription job for a local file path.

    Returns a small descriptor like:
      { "id": str, "status": "queued", "provider": "mock"|"assemblyai" }

    If `simulate` is True or `ASSEMBLYAI_API_KEY` is missing/unusable, a mock job is created
    which resolves immediately in `get_transcription_status`.
    """
    api_key = os.getenv("ASSEMBLYAI_API_KEY")

    if simulate or not api_key:
        payload = make_mock_completed_payload()
        job_id = f"mock-{uuid.uuid4().hex}"
        # Attach an id to payload for consistency with route response
        payload_with_id = {"id": job_id, **payload}
        MOCK_JOBS[job_id] = payload_with_id
        return {"id": job_id, "status": "queued", "provider": "mock"}

    # Real provider path; fall back to mock on failure (e.g., offline dev)
    try:
        upload_url = aa_upload_file(api_key, input_path)
        job_id = aa_start_transcript(api_key, upload_url)
        return {"id": job_id, "status": "queued", "provider": "assemblyai"}
    except Exception:
        payload = make_mock_completed_payload()
        job_id = f"mock-{uuid.uuid4().hex}"
        payload_with_id = {"id": job_id, **payload}
        MOCK_JOBS[job_id] = payload_with_id
        return {"id": job_id, "status": "queued", "provider": "mock"}


def get_transcription_status(job_id: str) -> Dict[str, object]:
    """Return the current status or completed payload for a given job id.

    - For mock jobs, returns the completed payload immediately.
    - For real jobs, proxies AssemblyAI status and maps to the contract when completed.
    """
    # Handle mock jobs first
    if job_id in MOCK_JOBS:
        return MOCK_JOBS[job_id]

    api_key = os.getenv("ASSEMBLYAI_API_KEY")
    if not api_key:
        return {"id": job_id, "status": "error", "detail": "No ASSEMBLYAI_API_KEY configured and not a mock id."}

    # Fetch provider status
    def _is_no_audio_error(msg: str) -> bool:
        m = (msg or "").lower()
        # Common provider messages for silent/invalid audio inputs
        needles = [
            "does not appear to contain audio",
            "no audio",
            "silent",
            "unable to detect audio",
            "transcoding failed",
            "no audio stream",
            "failed to decode audio",
        ]
        return any(n in m for n in needles)

    try:
        j = aa_get_transcript(api_key, job_id)
    except Exception as e:
        # Hide provider details; return simple error for polling UI
        detail = getattr(e, "reason", None) or str(e)
        return {
            "id": job_id,
            "status": "error",
            "detail": detail,
            "no_audio_detected": _is_no_audio_error(detail),
        }

    status = j.get("status") or j.get("status_text") or "processing"

    # Normalize to our statuses until completed
    if status in {"queued", "processing"}:
        return {"id": job_id, "status": status}
    if status == "error":
        err = j.get("error") or ""
        # Normalise provider 'no audio' failures to a completed, empty payload so the UI can continue gracefully
        if _is_no_audio_error(str(err)):
            payload = {
                "id": job_id,
                "status": "completed",
                "transcript_text": "",
                "sentiment_analysis_results": [],
                "totals": {"words": 0, "sentences": 0, "duration_secs": None},
                "no_audio_detected": True,
                "detail": str(err),
            }
            try:
                MOCK_JOBS[job_id] = payload  # cache for downstream consumers
            except Exception:
                pass
            return payload
        return {
            "id": job_id,
            "status": "error",
            "detail": err,
            "no_audio_detected": _is_no_audio_error(str(err)),
        }

    # Completed: map provider fields to the contract
    text = j.get("text") or ""
    sentiments = []
    for s in j.get("sentiment_analysis_results", []) or []:
        sentiments.append(
            {
                "text": s.get("text", ""),
                "sentiment": str(s.get("sentiment", "")).upper() or "NEUTRAL",
                "start": int(s.get("start", 0) or 0),
                "end": int(s.get("end", 0) or 0),
                "confidence": float(s.get("confidence", 0) or 0),
                **({"speaker": s.get("speaker")} if s.get("speaker") is not None else {}),
            }
        )

    totals = {
        "words": len(text.split()) if text else 0,
        "sentences": len(sentiments),
        "duration_secs": j.get("audio_duration") if isinstance(j.get("audio_duration"), (int, float)) else None,
    }

    payload = {
        "id": job_id,
        "status": "completed",
        "transcript_text": text,
        "sentiment_analysis_results": sentiments,
        "totals": totals,
    }

    # Cache completed real jobs so downstream routes can reuse without re-calling provider
    try:
        MOCK_JOBS[job_id] = payload
    except Exception:
        pass

    # Heuristic: empty text and zero/None duration likely indicates unusable audio
    if not text.strip() and not totals.get("duration_secs"):
        payload["no_audio_detected"] = True

    return payload


__all__ = [
    "create_transcription_job",
    "get_transcription_status",
]

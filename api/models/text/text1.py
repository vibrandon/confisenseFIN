"""
Provider-specific helpers for text transcription (AssemblyAI) and mock payloads.

This module encapsulates network calls and data shaping that are specific to
the transcription provider, keeping higher-level API logic separate.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Dict


def aa_headers(api_key: str) -> Dict[str, str]:
    return {
        "authorization": api_key,
        "content-type": "application/json",
    }


def aa_upload_file(api_key: str, file_path: str) -> str:
    """Upload local file to AssemblyAI and return the temporary URL.

    Uses chunked upload via /v2/upload; requires network and a valid API key.
    """
    url = "https://api.assemblyai.com/v2/upload"
    headers = {"authorization": api_key}
    # Stream file in chunks; AssemblyAI accepts multiple sequential POSTs to append data
    CHUNK = 5 * 1024 * 1024
    upload_url = None
    with open(file_path, "rb") as f:
        while True:
            data = f.read(CHUNK)
            if not data:
                break
            req = urllib.request.Request(url, data=data, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=120) as resp:
                body = resp.read().decode("utf-8")
                try:
                    j = json.loads(body)
                    upload_url = j.get("upload_url", upload_url)
                except Exception:
                    # Some implementations return empty bodies on subsequent chunks; keep last known URL
                    pass
    if not upload_url:
        raise RuntimeError("AssemblyAI upload failed: no upload_url returned")
    return upload_url


def aa_start_transcript(api_key: str, audio_url: str) -> str:
    req = urllib.request.Request(
        "https://api.assemblyai.com/v2/transcript",
        data=json.dumps(
            {
                "audio_url": audio_url,
                "sentiment_analysis": True,
                "disfluencies": True,
                "format_text": True,
            }
        ).encode("utf-8"),
        headers=aa_headers(api_key),
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        j = json.loads(resp.read().decode("utf-8"))
    job_id = j.get("id")
    if not job_id:
        raise RuntimeError("AssemblyAI: missing job id in response")
    return job_id


def aa_get_transcript(api_key: str, job_id: str) -> dict:
    url = f"https://api.assemblyai.com/v2/transcript/{urllib.parse.quote(job_id)}"
    req = urllib.request.Request(url, headers=aa_headers(api_key), method="GET")
    with urllib.request.urlopen(req, timeout=60) as resp:
        j = json.loads(resp.read().decode("utf-8"))
    return j


def make_mock_completed_payload() -> dict:
    """Return a deterministic demo payload that matches the contract expected by the app."""
    text = (
        "Thanks for taking the time today. I think we could probably approach this in phases. "
        "Maybe start with a simple prototype, and then, if that goes well, we can expand. "
        "I'm not sure about the timeline yet, but it seems likely we can deliver a draft next week."
    )
    # Approximate sentence spans (ms) for demo; real values come from provider
    sentiments = [
        {
            "text": "Thanks for taking the time today.",
            "sentiment": "POSITIVE",
            "start": 0,
            "end": 2500,
            "confidence": 0.94,
        },
        {
            "text": "I think we could probably approach this in phases.",
            "sentiment": "NEUTRAL",
            "start": 2500,
            "end": 7500,
            "confidence": 0.80,
        },
        {
            "text": "Maybe start with a simple prototype, and then, if that goes well, we can expand.",
            "sentiment": "NEUTRAL",
            "start": 7500,
            "end": 13500,
            "confidence": 0.78,
        },
        {
            "text": "I'm not sure about the timeline yet, but it seems likely we can deliver a draft next week.",
            "sentiment": "NEGATIVE",
            "start": 13500,
            "end": 20000,
            "confidence": 0.72,
        },
    ]
    return {
        "status": "completed",
        "transcript_text": text,
        "sentiment_analysis_results": sentiments,
        "totals": {
            "words": len(text.split()),
            "sentences": len(sentiments),
            "duration_secs": None,
        },
    }


__all__ = [
    "aa_headers",
    "aa_upload_file",
    "aa_start_transcript",
    "aa_get_transcript",
    "make_mock_completed_payload",
]


def get_transcript_by_id(transcript_id: str) -> dict:
    """
    Return a minimal transcript payload previously obtained elsewhere in the app.

    This helper does not call external APIs. It relies on the in-memory job store
    used by the transcription flow. If the transcript is not present or not
    completed, a descriptive exception is raised.

    Returns a dict with at least:
      { "id": str, "text": str, "audio_duration": float|None }
    """
    if not transcript_id or not str(transcript_id).strip():
        raise ValueError("transcript_id is required")

    # Import inside function to avoid import cycles
    try:
        from api.text import MOCK_JOBS  # type: ignore
    except Exception as e:  # pragma: no cover - defensive
        raise RuntimeError("Transcript store unavailable") from e

    payload = MOCK_JOBS.get(transcript_id)
    if not payload:
        raise LookupError(f"Transcript not found or not cached: {transcript_id}")

    status = str(payload.get("status") or "").lower()
    if status != "completed":
        raise RuntimeError(f"Transcript not ready: {transcript_id}")

    text = payload.get("transcript_text") or ""
    totals = payload.get("totals") or {}
    duration = totals.get("duration_secs") if isinstance(totals, dict) else None

    return {
        "id": str(transcript_id),
        "text": str(text),
        "audio_duration": float(duration) if isinstance(duration, (int, float)) else None,
    }

__all__.append("get_transcript_by_id")

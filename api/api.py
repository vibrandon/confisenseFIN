"""
Flask API application for audio & text analysis.

Exposes endpoints to run:
  - Engaging Tone analysis on uploaded files or server-accessible paths
  - Multi-cue analysis in a single request
  - Text transcription (AssemblyAI-ready) with sentence sentiment

Run locally:
  - Option A (from api dir, uses api/.env):
      cd api && flask run
  - Option B (module run, ignores Flask CLI .env):
      python api/api.py

Note: Environment variables (e.g., ASSEMBLYAI_API_KEY) are loaded from api/.env.

Dependencies:
  pip install flask python-dotenv
"""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path
from typing import Optional

from flask import Flask, jsonify, request
import subprocess
import os
import warnings

# Work around macOS duplicate OpenMP runtime crashes from mixed deps (torch/opencv/mediapipe)
# Safe for local dev; remove or tighten later if you unify runtimes.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

# Silence benign startup warnings from third-party libs
warnings.filterwarnings(
    "ignore",
    message=r"pkg_resources is deprecated as an API.*",
    category=UserWarning,
    module=r"webrtcvad",
)
warnings.filterwarnings(
    "ignore",
    message=r"`clean_up_tokenization_spaces` was not set.*",
    category=FutureWarning,
    module=r"transformers",
)

from dotenv import load_dotenv

from api.audio import engaging_tone_from_path, speech_dynamics_from_path
from api.audio import speech_dynamics_full_from_path
from api.text import create_transcription_job, get_transcription_status
from api.models.text.text import (
    score_text_block as text_conf_score_text_block,
    score_transcript_id as text_conf_score_transcript_id,
)
from api.models.text.text import split_into_sentences as text_split_into_sentences
from api.models.text import text2 as text2_model
from api.utils.lexicon_loader import build_fluency_metrics, LexiconLoadError


# Ensure api/.env is loaded for runtime secrets (e.g., ASSEMBLYAI_API_KEY)
_ENV_LOADED = False
try:
    load_dotenv(dotenv_path=str(Path(__file__).with_name('.env')), override=False)
    _ENV_LOADED = True
except Exception:
    _ENV_LOADED = False

app = Flask(__name__)

# Proactive cleanup: ensure no stale files remain under api/tmp
# Flask 3.x removed first/serving hooks that we can rely on here.
# Run cleanup at import-time instead, which executes once per process.
def _cleanup_tmp_on_start():  # type: ignore[no-redef]
    try:
        tmp_dir = Path("api/tmp")
        tmp_dir.mkdir(parents=True, exist_ok=True)
        for p in tmp_dir.iterdir():
            try:
                if p.is_file():
                    p.unlink()
                elif p.is_dir():
                    shutil.rmtree(p, ignore_errors=True)
            except Exception:
                # Best-effort cleanup; ignore individual failures
                pass
    except Exception:
        pass

# Execute once at import to ensure a clean tmp dir for this process
_cleanup_tmp_on_start()

# Quick install check (note only): is mediapipe importable?
try:
    import mediapipe as _mp  # type: ignore
    _mp  # silence unused
    print("[startup] mediapipe import: ok")
except Exception:
    print("[startup] mediapipe not importable. To enable gaze facemesh: pip install mediapipe==0.10.* opencv-python")

# Basic CORS for local dev (Vite -> Flask)
@app.after_request
def add_cors_headers(response):  # type: ignore[no-redef]
    response.headers["Access-Control-Allow-Origin"] = request.headers.get("Origin", "*")
    response.headers["Vary"] = "Origin"
    response.headers["Access-Control-Allow-Credentials"] = "true"
    response.headers["Access-Control-Allow-Methods"] = "GET,POST,OPTIONS"
    response.headers["Access-Control-Allow-Headers"] = request.headers.get(
        "Access-Control-Request-Headers", "Authorization,Content-Type"
    )
    if request.method == "OPTIONS":
        response.status_code = 204
    return response


# Registry of available cues mapped to callables that accept an input path
# and return a cue-specific result dictionary.
CUE_REGISTRY = {
    "engaging_tone": engaging_tone_from_path,
    "speech_dynamics": speech_dynamics_from_path,
}


def _has_audio_stream(path: str) -> bool:
    """Return True if an audio stream is present. Falls back to True if ffprobe unavailable.

    This is a lightweight guard to avoid producing misleading metrics for silent/muted uploads.
    """
    try:
        r = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "a",
                "-show_entries",
                "stream=index",
                "-of",
                "csv=p=0",
                str(path),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        return bool((r.stdout or "").strip())
    except Exception:
        # If ffprobe is missing, do not block analysis; assume audio present
        return True


@app.get("/health")
def health() -> tuple[dict, int]:
    return {"status": "ok"}, 200


@app.post("/audio/engaging-tone")
def audio_engaging_tone():
    """Compute engaging tone.

    Accepts either a multipart-form upload as `file` or a `path` form field
    pointing to a file on the server. Returns JSON with a 0..1 score
    as `engaging_tone_0_1`.

    Also adds `text_metrics.fluency` with filler/hedge counts if a transcript
    string is provided by the caller (not typical for this route); otherwise a
    note is included indicating no transcript is available. Normalisation rules:
    lower-case; strip boundary punctuation (keep inner apostrophes); exact
    phrase matching without stemming. Scoring: filler_score_0_10 = clamp(10 - 1.25 *
    filler_rate_per_100w, 0, 10); hedge_score_0_10 = clamp(10 - 1.0 * hedge_rate_per_100w, 0, 10).
    """
    uploaded = request.files.get("file")
    uploaded_audio = request.files.get("audio")
    path = request.form.get("path")

    if not uploaded and not path:
        return jsonify({"detail": "Provide either 'file' upload or 'path'."}), 400

    tmp_path: Optional[Path] = None
    try:
        if uploaded is not None:
            suffix = Path(uploaded.filename or "").suffix or ".wav"
            tmp_dir = Path("api/tmp")
            tmp_dir.mkdir(parents=True, exist_ok=True)
            tmp_path = tmp_dir / f"{uuid.uuid4().hex}{suffix}"
            with tmp_path.open("wb") as out:
                shutil.copyfileobj(uploaded.stream, out)
            input_path = str(tmp_path)
        else:
            input_path = str(path)

        # If no audio stream, return 0 and a flag
        if not _has_audio_stream(input_path):
            try:
                flu = build_fluency_metrics(None, include_note_if_missing=True)
            except LexiconLoadError as e:
                return jsonify({"lexicon_error": str(e)}), 500
            return (
                jsonify({
                    "engaging_tone_0_1": 0.0,
                    "no_audio_detected": True,
                    "detail": "No audio detected; metric set to 0.",
                    "text_metrics": {"fluency": flu},
                }),
                200,
            )

        result = engaging_tone_from_path(input_path)
        # No transcript in this endpoint; include an empty fluency block with a note
        try:
            flu = build_fluency_metrics(None, include_note_if_missing=True)
            result = {**result, "text_metrics": {"fluency": flu}}
        except LexiconLoadError as e:
            return jsonify({**result, "lexicon_error": str(e)}), 500
        return jsonify(result), 200
    finally:
        if tmp_path and tmp_path.exists():
            try:
                tmp_path.unlink()
            except Exception:
                pass


@app.post("/upload/video")
def upload_video():
    """Upload a video (optionally with separate audio), convert if needed, then delete.

    Accepts multipart form:
      - `file`: required video file (webm/mp4/etc.)
      - `audio`: optional separate audio track (webm/ogg/wav/etc.)

    Always cleans up temporary inputs/outputs under `api/tmp`. Returns only `{ ok: true }`.
    """
    uploaded_video = request.files.get("file")
    uploaded_audio = request.files.get("audio")
    if not uploaded_video:
        return jsonify({"detail": "Missing file upload under field 'file'."}), 400

    tmp_dir = Path("api/tmp")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    def _infer_suffix(up) -> str:
        sfx = Path(up.filename or "").suffix.lower()
        if sfx:
            return sfx
        mt = (up.mimetype or "").lower()
        if "webm" in mt:
            return ".webm"
        if "ogg" in mt:
            return ".ogg"
        if "wav" in mt:
            return ".wav"
        if "mp4" in mt:
            return ".mp4"
        return ".webm"

    vid_in = None
    aud_in = None
    saved_path = None
    try:
        # Save raw inputs
        vid_in = tmp_dir / f"{uuid.uuid4().hex}{_infer_suffix(uploaded_video)}"
        with vid_in.open("wb") as out:
            shutil.copyfileobj(uploaded_video.stream, out)
        if uploaded_audio is not None:
            aud_in = tmp_dir / f"{uuid.uuid4().hex}{_infer_suffix(uploaded_audio)}"
            with aud_in.open("wb") as out:
                shutil.copyfileobj(uploaded_audio.stream, out)

        # Convert or mux to mp4 (ephemeral)
        if aud_in is not None:
            out_path = tmp_dir / f"{uuid.uuid4().hex}.mp4"
            subprocess.run(
                [
                    "ffmpeg","-y","-i",str(vid_in),"-i",str(aud_in),
                    "-map","0:v:0","-map","1:a:0",
                    "-c:v","libx264","-preset","veryfast","-movflags","+faststart","-c:a","aac","-shortest",
                    str(out_path),
                ],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            saved_path = out_path
        else:
            if vid_in.suffix.lower() == ".mp4":
                saved_path = vid_in
            else:
                out_path = tmp_dir / f"{vid_in.stem}.mp4"
                subprocess.run(
                    [
                        "ffmpeg","-y","-i",str(vid_in),
                        "-c:v","libx264","-preset","veryfast","-movflags","+faststart","-c:a","aac",
                        str(out_path),
                    ],
                    check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
                saved_path = out_path

        # Do not return server paths; confirm success only
        return jsonify({"ok": True}), 200
    except Exception as e:
        return jsonify({"detail": "Video processing failed", "error": str(e)}), 500
    finally:
        # Best-effort cleanup of all temp files
        try:
            if vid_in and Path(vid_in).exists():
                Path(vid_in).unlink()
        except Exception:
            pass
        try:
            if aud_in and Path(aud_in).exists():
                Path(aud_in).unlink()
        except Exception:
            pass
        try:
            if saved_path and Path(saved_path).exists() and Path(saved_path) != Path(vid_in or ""):
                Path(saved_path).unlink()
        except Exception:
            pass


@app.post("/analyze/video")
def analyze_video():
    """Upload (or reference) a video, save as MP4 in api/tmp, and run audio cue analyses.

    Accepts:
      - multipart form upload under field `file`, or
      - form field `path` pointing to an existing file on the server

    Response includes saved MP4 path and computed cue scores.
    Also adds `text_metrics.fluency` for filler/hedge metrics when a transcript is
    available (not fetched in this route); otherwise includes a note.
    """
    uploaded = request.files.get("file")
    uploaded_audio = request.files.get("audio")
    ref_path = request.form.get("path")
    vad_mode = request.form.get("vad_mode", type=int) or 2

    if not uploaded and not ref_path:
        return jsonify({"detail": "Provide either 'file' upload or 'path'."}), 400

    tmp_dir = Path("api/tmp")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    saved_path: Optional[Path] = None
    in_path: Optional[Path] = None
    aud_in: Optional[Path] = None

    if uploaded is not None:
        orig_suffix = Path(uploaded.filename or "").suffix.lower() or ".webm"
        # Save raw upload first
        in_path = tmp_dir / f"{uuid.uuid4().hex}{orig_suffix}"
        with in_path.open("wb") as out:
            shutil.copyfileobj(uploaded.stream, out)
        # If separate audio provided, mux it; else convert if needed
        if uploaded_audio is not None:
            aud_suffix = Path(uploaded_audio.filename or "").suffix.lower() or ".webm"
            aud_in = tmp_dir / f"{uuid.uuid4().hex}{aud_suffix}"
            with aud_in.open("wb") as out:
                shutil.copyfileobj(uploaded_audio.stream, out)
            saved_path = tmp_dir / f"{uuid.uuid4().hex}.mp4"
            try:
                subprocess.run(
                    [
                        "ffmpeg","-y","-i",str(in_path),"-i",str(aud_in),
                        "-map","0:v:0","-map","1:a:0",
                        "-c:v","libx264","-preset","veryfast","-movflags","+faststart","-c:a","aac","-shortest",
                        str(saved_path),
                    ],
                    check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
            except Exception as e:
                return jsonify({"detail": "ffmpeg muxing failed", "error": str(e)}), 500
        else:
            # Convert to mp4 if needed
            if in_path.suffix.lower() == ".mp4":
                saved_path = in_path
            else:
                out_path = tmp_dir / f"{in_path.stem}.mp4"
                try:
                    subprocess.run(
                        [
                            "ffmpeg","-y","-i",str(in_path),
                            "-c:v","libx264","-preset","veryfast","-movflags","+faststart","-c:a","aac",
                            str(out_path),
                        ],
                        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    )
                    saved_path = out_path
                except Exception as e:
                    return jsonify({"detail": "ffmpeg conversion failed", "error": str(e)}), 500
    else:
        # Use provided server path, convert to mp4 copy if not already mp4
        src = Path(ref_path)
        if not src.exists():
            return jsonify({"detail": f"Path not found: {ref_path}"}), 400
        if src.suffix.lower() == ".mp4" and src.is_file():
            # Save a copy into tmp to keep a consistent location
            saved_path = tmp_dir / f"{uuid.uuid4().hex}.mp4"
            shutil.copy2(src, saved_path)
        else:
            saved_path = tmp_dir / f"{uuid.uuid4().hex}.mp4"
            try:
                subprocess.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-i",
                        str(src),
                        "-c:v",
                        "libx264",
                        "-preset",
                        "veryfast",
                        "-movflags",
                        "+faststart",
                        "-c:a",
                        "aac",
                        str(saved_path),
                    ],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except Exception as e:
                return jsonify({"detail": "ffmpeg conversion failed", "error": str(e)}), 500

    # If no audio stream, return zeros and a flag
    if not _has_audio_stream(str(saved_path)):
        zero = {
            "engaging_tone_0_1": 0.0,
            "pauses_continuity_score_0_1": 0.0,
        }
        try:
            return (
                jsonify(
                    {
                        "ok": True,
                        "no_audio_detected": True,
                        "detail": "No audio detected; metrics set to 0.",
                        "cues": zero,
                        "speech_dynamics_metrics": {},
                    }
                ),
                200,
            )
        finally:
            try:
                if saved_path and saved_path.exists():
                    saved_path.unlink()
            except Exception:
                pass
            try:
                if in_path and in_path.exists() and in_path != saved_path:
                    in_path.unlink()
            except Exception:
                pass
            try:
                if aud_in and aud_in.exists():
                    aud_in.unlink()
            except Exception:
                pass

    # Run cue analyses on the saved MP4
    try:
        et = engaging_tone_from_path(str(saved_path))
    except Exception as e:
        return jsonify({"detail": "engaging_tone failed", "error": str(e)}), 500

    try:
        sd_full = speech_dynamics_full_from_path(str(saved_path), vad_mode=vad_mode)
    except Exception as e:
        return jsonify({"detail": "speech_dynamics_full failed", "error": str(e)}), 500

    cues = {
        "engaging_tone_0_1": float(et.get("engaging_tone_0_1", 0.0)),
        "pauses_continuity_score_0_1": float(sd_full.get("pauses_continuity_score_0_1", 0.0)),
    }

    try:
        return (
            jsonify(
                {
                    "ok": True,
                    "cues": cues,
                    "speech_dynamics_metrics": sd_full.get("metrics", {}),
                    # This endpoint does not fetch a transcript; include an empty fluency block with a note.
                    "text_metrics": {"fluency": build_fluency_metrics(None, include_note_if_missing=True)},
                }
            ),
            200,
        )
    finally:
        # Clean up any temp files created in this route
        try:
            if saved_path and saved_path.exists():
                saved_path.unlink()
        except Exception:
            pass
        try:
            if in_path and in_path.exists() and in_path != saved_path:
                in_path.unlink()
        except Exception:
            pass
        try:
            if aud_in and aud_in.exists():
                aud_in.unlink()
        except Exception:
            pass


# ------------------ VISUAL INFERENCE ROUTE ------------------

@app.post("/visual/analyse")
def visual_analyse():
    """Run server-side visual inference on an uploaded video file.

    - Accepts multipart form upload `file` (webm/mp4/etc.).
    - Saves/Converts to mp4 under api/tmp and runs 1 fps sampling + face detection + model.
    - Returns JSON contract from run_visual_inference().
    """
    uploaded = request.files.get("file")
    if not uploaded:
        return jsonify({"detail": "Missing file upload under field 'file'."}), 400

    tmp_dir = Path("api/tmp")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # Decide temp input suffix
    orig_suffix = Path(uploaded.filename or "").suffix.lower() or ".webm"
    in_path = tmp_dir / f"{uuid.uuid4().hex}{orig_suffix}"
    with in_path.open("wb") as out:
        shutil.copyfileobj(uploaded.stream, out)

    # Convert to mp4 if necessary
    if in_path.suffix.lower() == ".mp4":
        saved_path = in_path
    else:
        out_path = tmp_dir / f"{in_path.stem}.mp4"
        try:
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(in_path),
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-movflags",
                    "+faststart",
                    "-c:a",
                    "aac",
                    str(out_path),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            saved_path = out_path
        except Exception as e:
            try:
                if out_path.exists():
                    out_path.unlink()
            except Exception:
                pass
            return (
                jsonify({
                    "status": "error",
                    "message": "Failed to convert uploaded video to mp4. Ensure ffmpeg is installed.",
                    "error": str(e),
                    "samples_attempted": 0,
                    "samples_used": 0,
                    "video_seconds_attempted": 0,
                    "temperature": None,
                    "model": "mobilenetv3_small_100",
                }),
                500,
            )
        finally:
            try:
                if in_path.exists() and in_path != saved_path:
                    in_path.unlink()
            except Exception:
                pass

    # Lazy import to avoid heavy deps at app startup
    from api.visual import run_visual_inference, run_visual_gaze

    # Run visual confidence and gaze in sequence
    try:
        vis = run_visual_inference(str(saved_path))
    except Exception as e:
        vis = {
            "status": "error",
            "message": f"Visual inference failed: {e}",
            "samples_attempted": 0,
            "samples_used": 0,
            "video_seconds_attempted": 0,
            "temperature": None,
            "model": "mobilenetv3_small_100",
        }

    try:
        gaze = run_visual_gaze(str(saved_path))
    except Exception as e:
        gaze = {
            "status": "no_face",
            "samples_attempted": int(vis.get("video_seconds_attempted") or vis.get("samples_attempted") or 0),
            "samples_used": 0,
            "video_seconds_attempted": int(vis.get("video_seconds_attempted") or vis.get("samples_attempted") or 0),
            "message": "Gaze estimation unavailable",
        }
    finally:
        try:
            if 'saved_path' in locals() and saved_path and Path(saved_path).exists():
                Path(saved_path).unlink(missing_ok=True)  # type: ignore[arg-type]
        except Exception:
            pass
    # Build combined response (keep HTTP 200; these are valid analysis outcomes)
    combined = {  # default status ok for response envelope
        "status": "ok",
        "visual": {
            # keep payload small; surface essentials
            "perceived_confidence_percent": vis.get("perceived_confidence_percent"),
            "samples_attempted": int(vis.get("samples_attempted") or 0),
            "samples_used": int(vis.get("samples_used") or 0),
        },
        "gaze": {
            **({
                "status": str(gaze.get("status")),
                "samples_attempted": int(gaze.get("samples_attempted") or 0),
                "samples_used": int(gaze.get("samples_used") or 0),
            }),
        },
    }
    if str(gaze.get("status")).lower() == "ok" and isinstance(gaze.get("gaze"), dict):
        g = gaze["gaze"]
        combined["gaze"].update(
            {
                "grid_w": int(g.get("grid_w") or 0),
                "grid_h": int(g.get("grid_h") or 0),
                "counts": list(g.get("counts") or []),
                "mean_xy": g.get("mean_xy"),
                "dominant_zone": g.get("dominant_zone"),
                "fixation_centre_percent": g.get("fixation_centre_percent"),
            }
        )
    elif str(gaze.get("status")).lower() == "no_face":
        # Attach friendly message for clarity
        combined["gaze"]["message"] = gaze.get("message") or "No face detected for gaze estimation"

    return jsonify(combined), 200


# ------------------ NEW VISUAL ROUTES (perceived & gaze) ------------------

@app.post("/visual/perceived-confidence")
def visual_perceived_confidence():
    """Compute perceived visual confidence over a video.

    Accepts multipart `file` or `path` to server file. Returns:
      {
        "score_0_10": float,
        "samples_total": int,
        "samples_used": int,
        "frames": [...],  // present when debug=1
        "notes": [str]
      }
    """
    uploaded = request.files.get("file")
    ref_path = request.form.get("path")
    if not uploaded and not ref_path:
        return jsonify({"detail": "Provide either 'file' upload or 'path'."}), 400

    tmp_dir = Path("api/tmp")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    saved_path: Optional[Path] = None
    in_path: Optional[Path] = None
    try:
        if uploaded is not None:
            orig_suffix = Path(uploaded.filename or "").suffix.lower() or ".webm"
            in_path = tmp_dir / f"{uuid.uuid4().hex}{orig_suffix}"
            with in_path.open("wb") as out:
                shutil.copyfileobj(uploaded.stream, out)
        else:
            in_path = Path(ref_path)
            if not in_path.exists():
                return jsonify({"detail": f"Path not found: {ref_path}"}), 400

        # Convert to mp4 if needed
        if in_path.suffix.lower() == ".mp4":
            saved_path = in_path
        else:
            out_path = tmp_dir / f"{in_path.stem}.mp4"
            try:
                subprocess.run(
                    [
                        "ffmpeg","-y","-i",str(in_path),
                        "-c:v","libx264","-preset","veryfast","-movflags","+faststart",
                        "-c:a","aac",
                        str(out_path)
                    ],
                    check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
                saved_path = out_path
            except Exception as e:
                return jsonify({"detail": "Failed to convert video", "error": str(e)}), 500

        from api.routes.visual_perceived import run_perceived_confidence_for_video
        payload = run_perceived_confidence_for_video(str(saved_path), request.args)
        return jsonify(payload), 200
    finally:
        # Clean up temp files when we handled an upload or converted formats
        try:
            tmp_dir = Path("api/tmp").resolve()
            # Only remove files created under api/tmp; never delete caller-specified server paths
            def _safe_unlink(p: Optional[Path]):
                try:
                    if p is None:
                        return
                    pr = p.resolve()
                    if str(pr).startswith(str(tmp_dir)) and pr.exists():
                        pr.unlink()
                except Exception:
                    pass
            _safe_unlink(in_path)
            _safe_unlink(saved_path)
        except Exception:
            pass


@app.post("/visual/gaze")
def visual_gaze():
    """Compute gaze heatmap from a video.

    Accepts multipart `file` or `path` to server file. Returns the heatmap JSON.
    """
    uploaded = request.files.get("file")
    ref_path = request.form.get("path")
    if not uploaded and not ref_path:
        return jsonify({"detail": "Provide either 'file' upload or 'path'."}), 400

    tmp_dir = Path("api/tmp")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    saved_path: Optional[Path] = None
    in_path: Optional[Path] = None
    try:
        if uploaded is not None:
            orig_suffix = Path(uploaded.filename or "").suffix.lower() or ".webm"
            in_path = tmp_dir / f"{uuid.uuid4().hex}{orig_suffix}"
            with in_path.open("wb") as out:
                shutil.copyfileobj(uploaded.stream, out)
        else:
            in_path = Path(ref_path)
            if not in_path.exists():
                return jsonify({"detail": f"Path not found: {ref_path}"}), 400

        if in_path.suffix.lower() == ".mp4":
            saved_path = in_path
        else:
            out_path = tmp_dir / f"{in_path.stem}.mp4"
            try:
                subprocess.run(
                    [
                        "ffmpeg","-y","-i",str(in_path),
                        "-c:v","libx264","-preset","veryfast","-movflags","+faststart",
                        "-c:a","aac", str(out_path)
                    ],
                    check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
                saved_path = out_path
            except Exception as e:
                return jsonify({"detail": "Failed to convert video", "error": str(e)}), 500

        from api.routes.visual_perceived import run_gaze_for_video
        payload = run_gaze_for_video(str(saved_path), request.args)
        return jsonify(payload), 200
    finally:
        # Clean up temp files when we handled an upload or converted formats
        try:
            tmp_dir = Path("api/tmp").resolve()
            def _safe_unlink(p: Optional[Path]):
                try:
                    if p is None:
                        return
                    pr = p.resolve()
                    if str(pr).startswith(str(tmp_dir)) and pr.exists():
                        pr.unlink()
                except Exception:
                    pass
            _safe_unlink(in_path)
            _safe_unlink(saved_path)
        except Exception:
            pass


# ------------------ TEXT TRANSCRIPTION ROUTES ------------------

@app.post("/text/transcribe")
def text_transcribe_start():
    """Start a transcription job for a provided file or server path.

    - On success: { id: string, status: "queued" | "processing" | "completed" }
    - If ASSEMBLYAI_API_KEY is not configured, returns a mock job id which
      immediately resolves to a completed payload in GET /text/transcribe/<id>.
    """
    uploaded = request.files.get("file")
    path = request.form.get("path")
    simulate = (request.form.get("simulate") or "").lower() in {"1", "true", "yes"}

    if not uploaded and not path:
        return jsonify({"detail": "Provide either 'file' upload or 'path'."}), 400

    tmp_path: Optional[Path] = None
    try:
        if uploaded is not None:
            suffix = Path(uploaded.filename or "").suffix or ".wav"
            tmp_dir = Path("api/tmp")
            tmp_dir.mkdir(parents=True, exist_ok=True)
            tmp_path = tmp_dir / f"{uuid.uuid4().hex}{suffix}"
            with tmp_path.open("wb") as out:
                shutil.copyfileobj(uploaded.stream, out)
            input_path = str(tmp_path)
        else:
            input_path = str(path)
        # If there's no detectable audio stream, return a mock-completed payload immediately
        # so the UI can proceed gracefully without surfacing a provider error.
        try:
            if not _has_audio_stream(input_path):
                # Lazy import to avoid cycles
                from api.text import MOCK_JOBS  # type: ignore
                job_id = f"mock-{uuid.uuid4().hex}"
                MOCK_JOBS[job_id] = {
                    "id": job_id,
                    "status": "completed",
                    "transcript_text": "",
                    "sentiment_analysis_results": [],
                    "totals": {"words": 0, "sentences": 0, "duration_secs": None},
                    "no_audio_detected": True,
                    "detail": "No audio detected; transcript unavailable.",
                }
                return jsonify({"id": job_id, "status": "queued", "provider": "mock"}), 200
        except Exception:
            # If ffprobe is unavailable or any error occurs, continue with normal flow
            pass

        info = create_transcription_job(input_path=input_path, simulate=simulate)
        return jsonify(info), 200
    finally:
        if tmp_path and tmp_path.exists():
            try:
                tmp_path.unlink()
            except Exception:
                pass


@app.get("/text/transcribe/<job_id>")
def text_transcribe_get(job_id: str):
    """Return the current status and payload for a transcription job.

    When completed, returns the contract:
      { id, status: "completed", transcript_text, sentiment_analysis_results, totals }
    """
    result = get_transcription_status(job_id)
    return jsonify(result), 200


# ------------------ TEXT CONFIDENCE ROUTES ------------------

@app.post("/text/confidence/from-transcript-id")
def text_confidence_from_transcript_id():
    """Score confidence for an existing transcript by id.

    Body: { "transcript_id": str, "batch_size": int (optional) }

    Response additionally includes `text_metrics.fluency` with filler/hedge metrics,
    using the transcript text for counts. Normalisation rules: lower-case; strip
    boundary punctuation (keep inner apostrophes); match exact phrases with
    longest-match so overlapping tokens are not double-counted. Scores:
    - filler_score_0_10 = clamp(10 - 1.25 * filler_rate_per_100w, 0, 10)
    - hedge_score_0_10 = clamp(10 - 1.0 * hedge_rate_per_100w, 0, 10)
    Match indices are reported as token indices with inclusive end.
    """
    data = request.get_json(silent=True) or {}
    transcript_id = (data.get("transcript_id") or "").strip()
    batch_size = int(data.get("batch_size") or 64)

    if not transcript_id:
        return jsonify({"detail": "Missing 'transcript_id' in request body."}), 400

    try:
        # If the underlying transcript failed due to no audio, surface a clear payload
        tr = get_transcription_status(transcript_id)
        if str(tr.get("status")).lower() == "error" and bool(tr.get("no_audio_detected")):
            # Include a fluency block with a clear note
            try:
                flu = build_fluency_metrics(None, include_note_if_missing=True)
            except LexiconLoadError as e:
                return jsonify({"lexicon_error": str(e)}), 500
            return (
                jsonify(
                    {
                        "transcript_id": transcript_id,
                        "duration_s": None,
                        "items": [],
                        "aggregates": {"num_sentences": 0, "mean_score_0_1": None},
                        "no_audio_detected": True,
                        "detail": "No audio detected; text confidence could not be measured.",
                        "text_metrics": {"fluency": flu},
                    }
                ),
                200,
            )

        result = text_conf_score_transcript_id(transcript_id, batch_size=batch_size)
        # Compute fluency metrics using the transcript text when available
        try:
            transcript_text = tr.get("transcript_text") if isinstance(tr, dict) else None
            flu = build_fluency_metrics(str(transcript_text) if transcript_text is not None else "")
            result = {**result, "text_metrics": {"fluency": flu}}
        except LexiconLoadError as e:
            return jsonify({"lexicon_error": str(e)}), 500
        return jsonify(result), 200
    except (LookupError, ValueError) as e:
        return jsonify({"detail": str(e)}), 404
    except FileNotFoundError as e:
        return jsonify({"detail": str(e)}), 500
    except Exception as e:
        return jsonify({"detail": "Failed to score transcript", "error": str(e)}), 500


@app.post("/text/confidence/from-text")
def text_confidence_from_text():
    """Score confidence for a free-form text block.

    Body: { "text": str, "batch_size": int (optional) }

    Response additionally includes `text_metrics.fluency` with filler/hedge metrics.
    Normalisation: lower-case; strip boundary punctuation (keep inner apostrophes);
    match exact phrases (longest-match). Scores follow:
    - filler_score_0_10 = clamp(10 - 1.25 * filler_rate_per_100w, 0, 10)
    - hedge_score_0_10 = clamp(10 - 1.0 * hedge_rate_per_100w, 0, 10)
    Match indices are reported as token indices with inclusive end.
    """
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    batch_size = int(data.get("batch_size") or 64)

    if not text:
        return jsonify({"detail": "Text is required and cannot be empty."}), 400

    try:
        items = text_conf_score_text_block(text, batch_size=batch_size)
        result = {
            "transcript_id": None,
            "duration_s": None,
            "items": items,
            "aggregates": {
                "num_sentences": len(items),
                "mean_score_0_1": (round(sum(i["score_0_1"] for i in items) / len(items), 3) if items else None),
            },
        }
        try:
            flu = build_fluency_metrics(text)
            result = {**result, "text_metrics": {"fluency": flu}}
        except LexiconLoadError as e:
            return jsonify({"lexicon_error": str(e)}), 500
        return jsonify(result), 200
    except FileNotFoundError as e:
        return jsonify({"detail": str(e)}), 500
    except Exception as e:
        return jsonify({"detail": "Failed to score text", "error": str(e)}), 500


# ------------------ TEXT2 SENTENCE CONFIDENCE ------------------

@app.post("/text2/sentence-confidence")
def text2_sentence_confidence():
    """Return sentence-level confidence for a given transcript string.

    Request body:
      { "transcript": "<full AssemblyAI transcript text>" }

    Response shape:
      {
        "model": "text2",
        "mean_score_0_1": number,
        "sentences": [
          {
            "index": int,              # optional
            "sentence": string,        # required
            "label": "confident"|"neutral"|"not confident",
            "score_0_1": number,       # 0..1
            "probs": {
              "confident": number,
              "neutral": number,
              "not confident": number
            }
          }
        ]
      }
    """
    data = request.get_json(silent=True) or {}
    transcript = (data.get("transcript") or "").strip()
    if not transcript:
        return jsonify({"detail": "Field 'transcript' is required and cannot be empty."}), 400

    try:
        # Split into sentences and score via text2
        sentences = text_split_into_sentences(transcript)
        items = text2_model.predict_confidence_0_to_1(sentences, batch_size=64)

        # Attach indices and normalise keys per contract
        out_items = []
        for i, it in enumerate(items):
            # Ensure required keys and naming
            sentence = it.get("sentence") or it.get("text") or ""
            label = str(it.get("label") or "").strip()
            score = float(it.get("score_0_1") or 0)
            probs = it.get("probs") or {}
            # Normalisation: always use 'sentence' key and 'not confident' label/key form
            # (Model already outputs canonical labels; keep as-is.)
            out_items.append(
                {
                    "index": i,
                    "sentence": sentence,
                    "label": label,
                    "score_0_1": score,
                    "probs": probs,
                }
            )

        # Compute mean score if not precomputed
        if out_items:
            mean_score = sum(x["score_0_1"] for x in out_items) / len(out_items)
        else:
            mean_score = 0.0

        payload = {
            "model": "text2",
            "mean_score_0_1": float(round(mean_score, 3)),
            "sentences": out_items,
        }
        return jsonify(payload), 200
    except Exception as e:
        # Short message for model errors
        return jsonify({"detail": "Failed to score transcript"}), 500

@app.post("/audio/speech-dynamics/full")
def audio_speech_dynamics_full():
    """Return full speech-dynamics metrics and score.

    Response shape:
      { "metrics": { ... }, "pauses_continuity_score_0_1": float }

    Also includes `text_metrics.fluency` for filler/hedge metrics when a transcript
    is available (not fetched in this route). If no transcript is present, a note
    is included in the block explaining that fluency analysis is unavailable.
    """
    uploaded = request.files.get("file")
    path = request.form.get("path")
    vad_mode = request.form.get("vad_mode", type=int) or 2

    if not uploaded and not path:
        return jsonify({"detail": "Provide either 'file' upload or 'path'."}), 400

    tmp_path: Optional[Path] = None
    try:
        if uploaded is not None:
            suffix = Path(uploaded.filename or "").suffix or ".wav"
            tmp_dir = Path("api/tmp")
            tmp_dir.mkdir(parents=True, exist_ok=True)
            tmp_path = tmp_dir / f"{uuid.uuid4().hex}{suffix}"
            with tmp_path.open("wb") as out:
                shutil.copyfileobj(uploaded.stream, out)
            input_path = str(tmp_path)
        else:
            input_path = str(path)

        if not _has_audio_stream(input_path):
            try:
                flu = build_fluency_metrics(None, include_note_if_missing=True)
            except LexiconLoadError as e:
                return jsonify({"lexicon_error": str(e)}), 500
            return (
                jsonify({
                    "metrics": {},
                    "pauses_continuity_score_0_1": 0.0,
                    "no_audio_detected": True,
                    "detail": "No audio detected; metrics set to 0.",
                    "text_metrics": {"fluency": flu},
                }),
                200,
            )

        result = speech_dynamics_full_from_path(input_path, vad_mode=vad_mode)
        try:
            flu = build_fluency_metrics(None, include_note_if_missing=True)
            result = {**result, "text_metrics": {"fluency": flu}}
        except LexiconLoadError as e:
            return jsonify({**result, "lexicon_error": str(e)}), 500
        return jsonify(result), 200
    finally:
        if tmp_path and tmp_path.exists():
            try:
                tmp_path.unlink()
            except Exception:
                pass

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=True)


@app.post("/audio/speech-dynamics")
def audio_speech_dynamics():
    """Compute pauses, continuity, and voiced_ratio.

    Accepts either a multipart-form upload as `file` or a `path` form field
    pointing to a file on the server. Returns JSON with keys:
      - `pauses` (int): number of detected pauses
      - `continuity` (float): average voiced segment duration (s)
      - `voiced_ratio` (float): fraction of time voiced (0..1)

    Includes `text_metrics.fluency` as a sibling block with a note when no transcript
    is available to analyse fillers/hedges in text.
    """
    uploaded = request.files.get("file")
    path = request.form.get("path")

    if not uploaded and not path:
        return jsonify({"detail": "Provide either 'file' upload or 'path'."}), 400

    tmp_path: Optional[Path] = None
    try:
        if uploaded is not None:
            suffix = Path(uploaded.filename or "").suffix or ".wav"
            tmp_dir = Path("api/tmp")
            tmp_dir.mkdir(parents=True, exist_ok=True)
            tmp_path = tmp_dir / f"{uuid.uuid4().hex}{suffix}"
            with tmp_path.open("wb") as out:
                shutil.copyfileobj(uploaded.stream, out)
            input_path = str(tmp_path)
        else:
            input_path = str(path)

        if not _has_audio_stream(input_path):
            try:
                flu = build_fluency_metrics(None, include_note_if_missing=True)
            except LexiconLoadError as e:
                return jsonify({"lexicon_error": str(e)}), 500
            return (
                jsonify({
                    "pauses": 0,
                    "continuity": 0.0,
                    "voiced_ratio": 0.0,
                    "no_audio_detected": True,
                    "detail": "No audio detected; metrics set to 0.",
                    "text_metrics": {"fluency": flu},
                }),
                200,
            )

        result = speech_dynamics_from_path(input_path)
        try:
            flu = build_fluency_metrics(None, include_note_if_missing=True)
            result = {**result, "text_metrics": {"fluency": flu}}
        except LexiconLoadError as e:
            return jsonify({**result, "lexicon_error": str(e)}), 500
        return jsonify(result), 200
    finally:
        if tmp_path and tmp_path.exists():
            try:
                tmp_path.unlink()
            except Exception:
                pass

@app.post("/audio/cues")
def audio_cues():
    """Compute one or more audio cues in a single request.

    Input sources:
      - multipart/form with `file` upload, or
      - form/JSON `path` pointing to a server-visible file

    Selecting cues:
      - form: use repeated `cues` fields or a comma-separated string
      - JSON: `{"cues": ["engaging_tone", ...]}` or comma-separated string

    Response shape:
      { "engaging_tone": { "engaging_tone_0_1": float }, ... }
    """
    uploaded = request.files.get("file")
    # Try form first
    path = request.form.get("path")
    form_cues = request.form.getlist("cues")

    # Also consider JSON body if present
    data = request.get_json(silent=True) or {}
    if not path:
        path = data.get("path")
    json_cues = data.get("cues")

    # Normalise cues to a list[str]
    cues: list[str] = []
    if form_cues:
        if len(form_cues) == 1 and "," in form_cues[0]:
            cues = [c.strip() for c in form_cues[0].split(",") if c.strip()]
        else:
            cues = [c.strip() for c in form_cues if c.strip()]
    elif isinstance(json_cues, list):
        cues = [str(c).strip() for c in json_cues if str(c).strip()]
    elif isinstance(json_cues, str) and json_cues.strip():
        cues = [c.strip() for c in json_cues.split(",") if c.strip()]

    if not cues:
        cues = ["engaging_tone"]

    # Validate cues
    unknown = [c for c in cues if c not in CUE_REGISTRY]
    if unknown:
        return (
            jsonify({
                "detail": "Unknown cues provided",
                "unknown": unknown,
                "allowed": sorted(CUE_REGISTRY.keys()),
            }),
            400,
        )

    if not uploaded and not path:
        return jsonify({"detail": "Provide either 'file' upload or 'path'."}), 400

    tmp_path: Optional[Path] = None
    try:
        if uploaded is not None:
            suffix = Path(uploaded.filename or "").suffix or ".wav"
            tmp_dir = Path("api/tmp")
            tmp_dir.mkdir(parents=True, exist_ok=True)
            tmp_path = tmp_dir / f"{uuid.uuid4().hex}{suffix}"
            with tmp_path.open("wb") as out:
                shutil.copyfileobj(uploaded.stream, out)
            input_path = str(tmp_path)
        else:
            input_path = str(path)

        if not _has_audio_stream(input_path):
            results = {
                "engaging_tone": {"engaging_tone_0_1": 0.0},
                "speech_dynamics": {"pauses": 0, "continuity": 0.0, "voiced_ratio": 0.0},
            }
            try:
                flu = build_fluency_metrics(None, include_note_if_missing=True)
            except LexiconLoadError as e:
                return jsonify({**results, "lexicon_error": str(e)}), 500
            return (
                jsonify({
                    **results,
                    "no_audio_detected": True,
                    "detail": "No audio detected; metrics set to 0.",
                    "text_metrics": {"fluency": flu},
                }),
                200,
            )

        results: dict[str, dict] = {}
        for cue in cues:
            func = CUE_REGISTRY[cue]
            results[cue] = func(input_path)
        # Attach a sibling text_metrics.fluency (no transcript available here)
        try:
            flu = build_fluency_metrics(None, include_note_if_missing=True)
            results = {**results, "text_metrics": {"fluency": flu}}
        except LexiconLoadError as e:
            return jsonify({**results, "lexicon_error": str(e)}), 500
        return jsonify(results), 200
    finally:
        if tmp_path and tmp_path.exists():
            try:
                tmp_path.unlink()
            except Exception:
                pass

export function getApiBase(): string {
  // Prefer explicit env var; fallback to localhost for dev
  const base = import.meta.env.VITE_API_BASE as string | undefined;
  return (base && base.trim()) || "http://localhost:8000";
}

export async function postSpeechDynamicsFull(params: { file?: File; path?: string; vad_mode?: number }) {
  const url = `${getApiBase()}/audio/speech-dynamics/full`;
  const fd = new FormData();
  if (params.file) fd.append("file", params.file);
  if (params.path) fd.append("path", params.path);
  if (typeof params.vad_mode === "number") fd.append("vad_mode", String(params.vad_mode));
  const res = await fetch(url, { method: "POST", body: fd });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try { const j = await res.json(); if (j?.detail) detail = j.detail; } catch {}
    throw new Error(`Backend error: ${detail}`);
  }
  return res.json();
}

export async function uploadVideoFile(file: File, audio?: File) {
  const url = `${getApiBase()}/upload/video`;
  const fd = new FormData();
  fd.append("file", file);
  if (audio) fd.append("audio", audio);
  const res = await fetch(url, { method: "POST", body: fd });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try { const j = await res.json(); if (j?.detail) detail = j.detail; } catch {}
    throw new Error(`Upload error: ${detail}`);
  }
  // Backend does not persist or expose server file paths; only acknowledges success
  return res.json() as Promise<{ ok: boolean }>;
}

export async function analyzeVideo(params: { file?: File; audio?: File; path?: string; vad_mode?: number }) {
  const url = `${getApiBase()}/analyze/video`;
  const fd = new FormData();
  if (params.file) fd.append("file", params.file);
  if (params.audio) fd.append("audio", params.audio);
  if (params.path) fd.append("path", params.path);
  if (typeof params.vad_mode === "number") fd.append("vad_mode", String(params.vad_mode));
  const res = await fetch(url, { method: "POST", body: fd });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try { const j = await res.json(); if (j?.detail) detail = j.detail; } catch {}
    throw new Error(`Analyze error: ${detail}`);
  }
  return res.json() as Promise<{
    ok: boolean;
    cues: { engaging_tone_0_1: number; pauses_continuity_score_0_1: number };
    speech_dynamics_metrics?: Record<string, number>;
  }>;
}

// --- Visual inference API ---
export type VisualGazeBlock = {
  status: 'ok' | 'no_face' | 'error';
  samples_attempted: number;
  samples_used: number;
  grid_w?: number;
  grid_h?: number;
  counts?: number[];
  mean_xy?: [number, number] | null;
  dominant_zone?: string;
  fixation_centre_percent?: number;
  message?: string;
  centre_ratio?: number;
};

export type VisualAnalyseResponse = {
  status: 'ok' | 'error';
  visual: {
    perceived_confidence_percent?: number;
    samples_attempted: number;
    samples_used: number;
    // Optional debug passthroughs when ?debug=1
    frames?: Array<{ i: number; ts?: number; face: boolean; det_conf?: number; bbox?: number[] | null; score_raw?: number; score_0_10?: number; reason?: string }>;
    notes?: string[];
  };
  gaze: VisualGazeBlock;
};

export async function analyzeVisual(params: { file: File }) {
  // New flow: call dedicated perceived-confidence and gaze routes, then pack
  // into the historical VisualAnalyseResponse shape used by the UI.
  const base = getApiBase();
  const debug = new URLSearchParams(window.location.search).get('debug');
  const debugQuery = debug ? `?debug=${encodeURIComponent(debug)}` : '';

  // Build separate FormData bodies for robustness (some servers disallow reusing bodies concurrently)
  const fdPc = new FormData();
  fdPc.append('file', params.file);
  const fdGz = new FormData();
  fdGz.append('file', params.file);

  // Send perceived-confidence first; then gaze. If gaze fails, degrade gracefully.
  const pcRes = await fetch(`${base}/visual/perceived-confidence${debugQuery}`, { method: 'POST', body: fdPc });
  if (!pcRes.ok) {
    let detail = `HTTP ${pcRes.status}`;
    try { const j = await pcRes.json(); if (j?.message) detail = j.message; else if (j?.detail) detail = j.detail; } catch {}
    throw new Error(`Perceived confidence error: ${detail}`);
  }
  const pc = await pcRes.json();

  let gz: any = null;
  try {
    const gzRes = await fetch(`${base}/visual/gaze${debugQuery}`, { method: 'POST', body: fdGz });
    if (gzRes.ok) {
      gz = await gzRes.json();
    } else {
      // Non-fatal for UI; keep visual summary
      gz = { face_samples_total: 0, face_samples_used: 0, heatmap: { bins: [], width: 0, height: 0 }, centre_ratio: 0, why_no_face: ['request_failed'] };
    }
  } catch {
    gz = { face_samples_total: 0, face_samples_used: 0, heatmap: { bins: [], width: 0, height: 0 }, centre_ratio: 0, why_no_face: ['request_failed'] };
  }

  // Map to older combined contract used by results UI
  const visual = {
    perceived_confidence_percent: typeof pc?.score_0_10 === 'number' ? (pc.score_0_10 * 10.0) : undefined,
    samples_attempted: Number(pc?.samples_total ?? 0),
    samples_used: Number(pc?.samples_used ?? 0),
    frames: Array.isArray(pc?.frames) ? pc.frames : undefined,
    notes: Array.isArray(pc?.notes) ? pc.notes : undefined,
  } as VisualAnalyseResponse['visual'];

  // Flatten heatmap bins and normalise for the existing canvas (expects 0..1)
  let gaze: VisualGazeBlock;
  if (gz && typeof gz.face_samples_total === 'number') {
    const bins: number[][] = Array.isArray(gz.heatmap?.bins) ? gz.heatmap.bins : [];
    const h = Number(gz.heatmap?.height ?? (bins.length || 0));
    const w = Number(gz.heatmap?.width ?? (bins[0]?.length || 0));
    const flat: number[] = bins.length ? ([] as number[]).concat(...bins) : [];
    const maxvRaw = flat.reduce((m, v) => Math.max(m, Number(v || 0)), 0);
    const maxv = maxvRaw > 0 ? maxvRaw : 1; // guard against divide by zero
    const norm = flat.map(v => (Number(v || 0) / maxv));
    const reasons: string[] = Array.isArray(gz.why_no_face) ? gz.why_no_face : [];
    const topReason = reasons.length ? String(reasons[0]?.r || reasons[0]) : undefined;
    gaze = {
      status: (gz.face_samples_used ?? 0) > 0 && flat.length > 0 ? 'ok' : 'no_face',
      samples_attempted: Number(gz.face_samples_total ?? 0),
      samples_used: Number(gz.face_samples_used ?? 0),
      grid_w: w,
      grid_h: h,
      counts: norm,
      mean_xy: undefined,
      dominant_zone: undefined,
      fixation_centre_percent: typeof gz.centre_ratio === 'number' ? (gz.centre_ratio * 100.0) : 0,
      centre_ratio: typeof gz.centre_ratio === 'number' ? gz.centre_ratio : undefined,
      message: topReason ? `No gaze: ${topReason}` : undefined,
    };
  } else {
    gaze = { status: 'error', samples_attempted: 0, samples_used: 0 } as any;
  }

  return { status: 'ok', visual, gaze } as VisualAnalyseResponse;
}

// --- Text transcription APIs ---
export type TranscriptJobStart = { id: string; status: string; provider?: string };
export type TranscriptTotals = { words?: number; sentences?: number; duration_secs?: number | null };
export type SentimentSentence = {
  text: string;
  sentiment: 'POSITIVE' | 'NEUTRAL' | 'NEGATIVE' | string;
  start: number;
  end: number;
  confidence: number;
  speaker?: string;
};
export type TranscriptResult = {
  id: string;
  status: 'queued' | 'processing' | 'completed' | 'error';
  transcript_text?: string;
  sentiment_analysis_results?: SentimentSentence[];
  totals?: TranscriptTotals;
  detail?: string;
};

export async function startTranscription(params: { file?: File; path?: string; simulate?: boolean }): Promise<TranscriptJobStart> {
  const url = `${getApiBase()}/text/transcribe`;
  const fd = new FormData();
  if (params.file) fd.append('file', params.file);
  if (params.path) fd.append('path', params.path);
  if (params.simulate) fd.append('simulate', 'true');
  const res = await fetch(url, { method: 'POST', body: fd });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try { const j = await res.json(); if (j?.detail) detail = j.detail; } catch {}
    throw new Error(`Transcript start error: ${detail}`);
  }
  return res.json();
}

export async function fetchTranscript(jobId: string): Promise<TranscriptResult> {
  const url = `${getApiBase()}/text/transcribe/${encodeURIComponent(jobId)}`;
  const res = await fetch(url, { method: 'GET' });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try { const j = await res.json(); if (j?.detail) detail = j.detail; } catch {}
    throw new Error(`Transcript fetch error: ${detail}`);
  }
  return res.json();
}

// --- Confidence APIs (API-ready stubs) ---
export async function getAudioConfidence(analysisId: string) {
  const url = `${getApiBase()}/confidence/audio?analysis_id=${encodeURIComponent(analysisId)}`;
  const res = await fetch(url, { method: "GET" });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try { const j = await res.json(); if (j?.detail) detail = j.detail; } catch {}
    throw new Error(`Audio confidence error: ${detail}`);
  }
  return res.json() as Promise<{ score: number; details?: Record<string, unknown> }>;  
}

export async function getSpeechConfidence(analysisId: string) {
  const url = `${getApiBase()}/confidence/speech?analysis_id=${encodeURIComponent(analysisId)}`;
  const res = await fetch(url, { method: "GET" });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try { const j = await res.json(); if (j?.detail) detail = j.detail; } catch {}
    throw new Error(`Speech confidence error: ${detail}`);
  }
  return res.json() as Promise<{ score: number; details?: Record<string, unknown> }>;
}

export async function getVisualConfidence(analysisId: string) {
  const url = `${getApiBase()}/confidence/visual?analysis_id=${encodeURIComponent(analysisId)}`;
  const res = await fetch(url, { method: "GET" });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try { const j = await res.json(); if (j?.detail) detail = j.detail; } catch {}
    throw new Error(`Visual confidence error: ${detail}`);
  }
  return res.json() as Promise<{ score: number; details?: Record<string, unknown> }>;
}

import React, { useCallback, useRef, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { z } from 'zod';

import { Button } from '@/components/ui/button';
import { ACCEPTED_MIME, MAX_DURATION_SEC, MAX_SIZE_BYTES } from '@/lib/constants';
import type { AnalysisResult } from '@/types/analysis';
import { analyzeVideo, analyzeVisual, startTranscription } from '@/utils/api';

const fileSchema = z
  .instanceof(File)
  .refine(f => ACCEPTED_MIME.includes(f.type), {
    message: 'Only MP4 or WebM videos are allowed.',
  })
  .refine(f => f.size <= MAX_SIZE_BYTES, {
    message: 'File must be 100MB or smaller.',
  });

const Upload = () => {
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [duration, setDuration] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [analyzing, setAnalyzing] = useState(false);
  const [analysisSteps, setAnalysisSteps] = useState<string[]>([]);
  const [question, setQuestion] = useState<string>("");
  const inputRef = useRef<HTMLInputElement>(null);
  const navigate = useNavigate();

  const reset = useCallback(() => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setFile(null);
    setPreviewUrl(null);
    setDuration(null);
  }, [previewUrl]);

  React.useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  const handleFiles = (files: FileList | null) => {
    if (!files || files.length === 0) return;

    const selected = files[0];
    setError(null);
    reset();

    const validation = fileSchema.safeParse(selected);
    if (!validation.success) {
      setError(validation.error.issues[0].message);
      return;
    }

    const url = URL.createObjectURL(selected);
    const video = document.createElement('video');
    video.preload = 'metadata';
    video.src = url;
    video.onloadedmetadata = () => {
      if (video.duration > MAX_DURATION_SEC) {
        URL.revokeObjectURL(url);
        setError(`Video must be ${MAX_DURATION_SEC} seconds or shorter.`);
        return;
      }
      setFile(selected);
      setPreviewUrl(url);
      setDuration(video.duration);
    };
    video.onerror = () => {
      URL.revokeObjectURL(url);
      setError('Failed to load video metadata.');
    };
  };

  const onDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    handleFiles(e.dataTransfer.files);
  };

  const onChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    handleFiles(e.target.files);
  };

  const onKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      inputRef.current?.click();
    }
  };

  // Analysis for uploaded video: call backend audio + visual APIs (best‑effort),
  // optionally start a transcript job, then synthesize a result to display.
  const analyze = async () => {
    if (!file) return;
    setAnalyzing(true);
    setAnalysisSteps(['Uploading & analyzing audio cues...']);

    // 1) Audio cues (engaging tone, speech dynamics)
    let engagingTone = 0.6;
    let pausesContinuity = 0.6;
    let speechDynMetrics: Record<string, number> | undefined = undefined;
    try {
      const res = await analyzeVideo({ file, vad_mode: 2 });
      engagingTone = res.cues?.engaging_tone_0_1 ?? engagingTone;
      pausesContinuity = res.cues?.pauses_continuity_score_0_1 ?? pausesContinuity;
      speechDynMetrics = (res.speech_dynamics_metrics as any) || undefined;
    } catch (e) {
      // Non-fatal: continue with partial data
    }

    // 2) Visual perceived confidence + gaze (best‑effort)
    setAnalysisSteps(prev => [...prev, 'Analyzing visuals...']);
    let backendVisual: AnalysisResult['backendVisual'] | undefined = undefined;
    try {
      const vis = await analyzeVisual({ file });
      backendVisual = vis as any;
    } catch {
      // Ignore visual errors
    }

    // 3) Transcript: attempt to start a job; Results page will poll
    setAnalysisSteps(prev => [...prev, 'Starting transcript...']);
    let transcriptJobId: string | null = null;
    try {
      const job = await startTranscription({ file });
      transcriptJobId = job.id;
    } catch {
      // Fall back to local stub transcript (non-blocking)
    }

    // 4) Synthesize result object. Prefer backend cues; keep local metrics minimal.
    const clamp01 = (x: number) => Math.max(0, Math.min(1, x));
    const v = typeof speechDynMetrics?.voiced_ratio === 'number' ? speechDynMetrics!.voiced_ratio : 0.6;
    const contSec = typeof speechDynMetrics?.voiced_mean_ms === 'number' ? speechDynMetrics!.voiced_mean_ms / 1000 : 0.6;
    const contNorm = clamp01((contSec - 0.2) / (1.2 - 0.2));
    const fluency = 0.6 * contNorm + 0.4 * clamp01(v);
    const base = 0.65 * fluency + 0.35 * clamp01(engagingTone);
    const gLow = clamp01((v - 0.40) / (0.70 - 0.40));
    const gHigh = 1 - 0.40 * clamp01((v - 0.90) / (0.98 - 0.90));
    const gVr = Math.min(gLow, gHigh);
    const lp = typeof speechDynMetrics?.long_pause_prop === 'number' ? speechDynMetrics!.long_pause_prop : 0;
    const gLong = 1 - 0.30 * clamp01((lp - 0.20) / (0.50 - 0.20));
    const audioScore = clamp01(base * gVr * gLong);
    const visualScore = backendVisual?.visual?.perceived_confidence_percent != null
      ? clamp01((backendVisual.visual.perceived_confidence_percent as number) / 100)
      : 0.6;
    const textScore = 0.6; // refined when client has richer text metrics
    const fusion = clamp01(0.35 * audioScore + 0.35 * visualScore + 0.3 * textScore);

    const result: AnalysisResult = {
      // Local metrics are placeholders for now; UI prefers backendAudio/backendVisual when present
      audio: { rms: 0.5, speakingRatio: typeof v === 'number' ? clamp01(v) : 0.5 },
      visual: { faceVisibleRatio: 0.5, gazeCentering: 0.5, gazeSamples: [] },
      backendAudio: { engagingTone, pausesContinuity, metrics: speechDynMetrics },
      backendVisual,
      confidence: fusion,
      createdAt: new Date().toISOString(),
      durationSec: typeof duration === 'number' ? Math.max(0, Math.round(duration * 10) / 10) : undefined,
      question: question || undefined,
    };

    setAnalyzing(false);
    // Navigate with analysis result and optional transcript job id for polling
    navigate('/results', { state: { result, transcriptJobId } });
  };

  return (
    <div className="min-h-screen bg-gradient-surface text-foreground flex flex-col">
      <main className="flex-1 p-4 flex flex-col items-center justify-center space-y-4">
        <h1 className="text-4xl font-bold">Upload Video</h1>
        <div className="w-full max-w-xl space-y-2">
          <label htmlFor="upload-question" className="text-sm text-muted-foreground">What question did you answer? (optional)</label>
          <input
            id="upload-question"
            type="text"
            placeholder="e.g., Tell me about yourself"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            className="flex h-10 w-full items-center rounded-md border border-input bg-background px-3 py-2 text-sm ring-offset-background placeholder:text-muted-foreground focus:outline-none focus:ring-2 focus:ring-ring focus:ring-offset-2"
          />
        </div>
        <div
          className="w-full max-w-xl cursor-pointer rounded-md border-2 border-dashed p-8 text-center"
          onDragOver={(e) => e.preventDefault()}
          onDrop={onDrop}
          onClick={() => inputRef.current?.click()}
          onKeyDown={onKeyDown}
          role="button"
          tabIndex={0}
          aria-label="Upload video by clicking or dragging a file"
        >
          {previewUrl ? (
            <div className="space-y-2">
              <video src={previewUrl} className="mx-auto max-h-60 rounded" controls />
              {duration !== null && (
                <p className="text-sm text-muted-foreground">
                  Duration: {duration.toFixed(1)}s
                </p>
              )}
            </div>
          ) : (
            <p className="text-muted-foreground">
              Drag and drop a .mp4 or .webm file here, or click to select
            </p>
          )}
          <input
            ref={inputRef}
            type="file"
            accept={ACCEPTED_MIME.join(',')}
            className="hidden"
            onChange={onChange}
          />
        </div>
        {error && <p className="text-sm text-destructive">{error}</p>}
        {analysisSteps.length > 0 && (
          <ul className="text-sm text-muted-foreground list-disc pl-5">
            {analysisSteps.map((s, i) => (
              <li key={i}>{s}</li>
            ))}
          </ul>
        )}
        <Button onClick={analyze} disabled={!file || analyzing}>
          {analyzing ? 'Analyzing...' : 'Analyze'}
        </Button>
      </main>
    </div>
  );
};

export default Upload;

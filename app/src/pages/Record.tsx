import React, { useCallback, useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { Button } from '@/components/ui/button';
import { RecorderPanel } from '@/components/analysis/RecorderPanel';
import type { AnalysisResult, TextMetrics } from '@/types/analysis';
import { analyzeVideo, analyzeVisual, startTranscription } from '@/utils/api';
import { QuestionGenerator } from '@/components/analysis/QuestionGenerator';
// No backend: run local analysis only

const Record = () => {
    const [recordMeta, setRecordMeta] = useState<{
      videoBlob: Blob; audioBlob: Blob; gazeSamples: { x: number; y: number }[]; faceVisibleRatio: number; avgVolume: number; durationMs: number; speakingRatio: number;
    } | null>(null);
  const [analyzing, setAnalyzing] = useState(false);
  const [analysisSteps, setAnalysisSteps] = useState<string[]>([]);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const navigate = useNavigate();
  const [question, setQuestion] = useState<string>("");
  const [category, setCategory] = useState<string>("General");

  const reset = useCallback(() => {
    setRecordMeta(null);
    setPreviewUrl(null);
  }, []);

  useEffect(() => {
    if (recordMeta) {
      const url = URL.createObjectURL(recordMeta.videoBlob);
      setPreviewUrl(url);
      return () => URL.revokeObjectURL(url);
    }
  }, [recordMeta]);

  // Local analysis only: compute simple audio/visual metrics and synthesize a score.
  const runAnalysis = useCallback(async () => {
    if (!recordMeta) return;
    setAnalyzing(true);
    setAnalysisSteps(['Uploading & analyzing audio cues...', 'Processing visuals...']);

    // Send recorded video to backend to save in api/tmp (as .mp4) and analyze audio cues
    let engagingTone = 0.6;
    let pausesContinuity = 0.6;
    let speechDynMetrics: Record<string, number> | undefined = undefined;
    let videoFile: File | null = null;
    try {
      const name = 'recording.webm';
      videoFile = new File([recordMeta.videoBlob], name, { type: recordMeta.videoBlob.type || 'video/webm' });
      const audioFile = new File([recordMeta.audioBlob], 'recording_audio.webm', { type: recordMeta.audioBlob.type || 'audio/webm' });
      const res = await analyzeVideo({ file: videoFile, audio: audioFile, vad_mode: 2 });
      engagingTone = res.cues?.engaging_tone_0_1 ?? engagingTone;
      pausesContinuity = res.cues?.pauses_continuity_score_0_1 ?? pausesContinuity;
      speechDynMetrics = (res.speech_dynamics_metrics as any) || undefined;
    } catch (e) {
      // Non-fatal: continue with local estimates if backend unavailable
    }
    
    const audioMetrics = { rms: Math.min(1, recordMeta.avgVolume * 1.2), speakingRatio: Math.max(0, Math.min(1, recordMeta.speakingRatio)) };
    await new Promise(r => setTimeout(r, 400));

    // No transcription without backend; continue without text metrics.
    let text: TextMetrics | undefined = undefined;

    setAnalysisSteps(prev => [...prev, 'Analyzing visuals...']);
    // Attempt server-side visual inference (best-effort)
    let backendVisual: AnalysisResult['backendVisual'] | undefined = undefined;
    if (videoFile) {
      try {
        const vis = await analyzeVisual({ file: videoFile });
        backendVisual = vis as any;
      } catch {
        // Ignore backend visual errors in this flow
      }
    }
    
      const centerScores = recordMeta.gazeSamples.map(
        (g: { x: number; y: number }) =>
          1 - Math.min(1, (Math.abs(g.x - 0.5) * 2 + Math.abs(g.y - 0.5) * 2) / 2)
      );
    const gazeCentering = centerScores.length ? (centerScores.reduce((a: number, b: number) => a + b, 0) / centerScores.length) : 0;
    const visualMetrics = { faceVisibleRatio: recordMeta.faceVisibleRatio, gazeCentering, gazeSamples: recordMeta.gazeSamples };
    await new Promise(r => setTimeout(r, 300));

    setAnalysisSteps(prev => [...prev, 'Calculating scores...']);

    // Prefer backend cues + metrics to define audio score when available (short-term formula)
    // fluency = 0.6*cont_norm + 0.4*voiced_ratio, base = 0.65*fluency + 0.35*engagingTone
    // gates on voiced_ratio (low <0.70, high >0.90) and optional long_pause_prop
    const clamp01 = (x: number) => Math.max(0, Math.min(1, x));
    const v = typeof speechDynMetrics?.voiced_ratio === 'number' ? speechDynMetrics!.voiced_ratio : (recordMeta.speakingRatio ?? 0);
    const contSec = typeof speechDynMetrics?.voiced_mean_ms === 'number' ? speechDynMetrics!.voiced_mean_ms / 1000 : 0;
    const contNorm = clamp01((contSec - 0.2) / (1.2 - 0.2));
    const fluency = 0.6 * contNorm + 0.4 * clamp01(v);
    const base = 0.65 * fluency + 0.35 * clamp01(engagingTone);
    const gLow = clamp01((v - 0.40) / (0.70 - 0.40));
    const gHigh = 1 - 0.40 * clamp01((v - 0.90) / (0.98 - 0.90));
    const gVr = Math.min(gLow, gHigh);
    const lp = typeof speechDynMetrics?.long_pause_prop === 'number' ? speechDynMetrics!.long_pause_prop : 0;
    const gLong = 1 - 0.30 * clamp01((lp - 0.20) / (0.50 - 0.20));
    const audioScoreBackend = clamp01(base * gVr * gLong);
    const audioScore = audioScoreBackend;
    const textScore = text ? Math.min(1, (Math.max(0, Math.min(220, (text.wpm))) / 220) * 0.8 + (1 - Math.min(1, text.fillerWordCount / 10)) * 0.2) : 0.6;
    const visualScore = 0.6 * visualMetrics.gazeCentering + 0.4 * visualMetrics.faceVisibleRatio;
    const confidence = Math.max(0, Math.min(1, 0.35*audioScore + 0.35*visualScore + 0.3*textScore));

    const res: AnalysisResult = {
      audio: audioMetrics,
      visual: visualMetrics,
      text,
      backendAudio: { engagingTone, pausesContinuity, metrics: speechDynMetrics },
      backendVisual,
      confidence,
      createdAt: new Date().toISOString(),
      durationSec: Math.max(0, Math.round((recordMeta.durationMs ?? 0) / 100) / 10),
      question: question || undefined,
    };

    // Stateless mode: do not persist results; navigate with in-memory state only

    // Try to start a transcript job by uploading the audio file (best-effort)
    let transcriptJobId: string | null = null;
    try {
      const audioFile = new File([recordMeta.audioBlob], 'recording_audio.webm', { type: recordMeta.audioBlob.type || 'audio/webm' });
      const job = await startTranscription({ file: audioFile });
      transcriptJobId = job.id;
    } catch {
      // If audio upload fails, try the video file as a fallback
      try {
        if (videoFile) {
          const job2 = await startTranscription({ file: videoFile });
          transcriptJobId = job2.id;
        }
      } catch {}
    }

    setAnalyzing(false);
    navigate('/results', { state: { result: res, transcriptJobId } });
  }, [recordMeta, navigate]);

  return (
    <div className="min-h-screen bg-gradient-surface text-foreground flex flex-col">
      <main className="flex-1 flex flex-col items-center justify-center p-4 space-y-6">
        <QuestionGenerator
          question={question}
          category={category}
          showControls={!recordMeta}
          onChange={({ question: q, category: c }) => {
            setQuestion(q);
            setCategory(c);
          }}
        />
        {!recordMeta && (
          <>
            <RecorderPanel
              onRecorded={(m) => setRecordMeta(m)}
              startDisabled={!question || !question.trim()}
              startHint="Select a question to enable recording."
            />
          </>
        )}
        {recordMeta && (
          <div className="w-full flex flex-col items-center space-y-4">
            {previewUrl && (
              <video className="w-[640px] h-[360px] rounded-lg" controls src={previewUrl} />
            )}
            {analyzing && (
              <ul className="text-sm text-muted-foreground list-disc pl-5">
                {analysisSteps.map((s, i) => (
                  <li key={i}>{s}</li>
                ))}
              </ul>
            )}
            <div className="flex gap-2">
              <Button onClick={runAnalysis} disabled={analyzing}>{analyzing ? 'Analysing...' : 'Analyse Recording'}</Button>
              <Button variant="secondary" onClick={reset} disabled={analyzing}>Record Again</Button>
            </div>
          </div>
        )}
      </main>
    </div>
  );
};

export default Record;

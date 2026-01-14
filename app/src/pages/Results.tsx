import React, { useEffect, useMemo, useRef, useState } from 'react';
import { useLocation, useNavigate } from 'react-router-dom';
import { Button } from '@/components/ui/button';
import type { AnalysisResult } from '@/types/analysis';
import { OverallConfidenceCard } from '@/components/analysis/OverallConfidenceCard';
import { AudioConfidenceAnalysis } from '@/components/analysis/AudioConfidenceAnalysis';
import { TextConfidenceAnalysis } from '@/components/analysis/TextConfidenceAnalysis';
import { fetchTranscript } from '@/utils/api';
import { VisualConfidenceAnalysis } from '@/components/analysis/VisualConfidenceAnalysis';
import { fetchText2SentenceConfidence, type Text2Response } from '@/services/text2Service';

const Results = () => {
  const location = useLocation();
  const navigate = useNavigate();
  const initialState = (location.state as { result?: AnalysisResult; transcriptJobId?: string } | null) || null;
  const initialResult = initialState?.result || null;
  const transcriptJobId = initialState?.transcriptJobId || null;
  const [result] = useState<AnalysisResult | null>(initialResult);
  const [trLoading, setTrLoading] = useState<boolean>(!!transcriptJobId);
  const [trError, setTrError] = useState<string | null>(null);
  const [trData, setTrData] = useState<{
    transcript_text: string;
    sentiment_analysis_results: { text: string; sentiment: string; start: number; end: number; confidence: number; speaker?: string }[];
    totals?: { words?: number; sentences?: number; duration_secs?: number | null };
  } | null>(null);
  // text2 sentence-level confidence state
  const [t2Loading, setT2Loading] = useState<boolean>(false);
  const [t2Error, setT2Error] = useState<string | null>(null);
  const [t2Data, setT2Data] = useState<Text2Response | null>(null);
  const t2DidFetch = useRef<boolean>(false);

  if (!result) {
    return (
      <div className="min-h-screen bg-gradient-surface text-foreground flex flex-col">
        <main className="flex-1 flex items-center justify-center">
          <div className="text-center space-y-4">
            <p>No analysis result found.</p>
            <Button onClick={() => navigate('/record')}>Record a video</Button>
          </div>
        </main>
      </div>
    );
  }

  // Poll transcript job if provided
  useEffect(() => {
    let stop = false;
    if (!transcriptJobId) {
      setTrLoading(false);
      return;
    }
    setTrLoading(true);
    setTrError(null);

    let attempt = 0;
    const maxAttempts = 40; // ~40s at 1s intervals
    const tick = async () => {
      if (stop) return;
      attempt += 1;
      try {
        const res = await fetchTranscript(transcriptJobId);
        if (res.status === 'completed') {
          setTrData({
            transcript_text: res.transcript_text || '',
            sentiment_analysis_results: res.sentiment_analysis_results || [],
            totals: res.totals,
          });
          setTrLoading(false);
          return;
        }
        if (res.status === 'error') {
          setTrError(res.detail || 'Transcript error');
          setTrLoading(false);
          return;
        }
      } catch (e: any) {
        setTrError(e?.message || 'Transcript fetch failed');
        setTrLoading(false);
        return;
      }
      if (attempt < maxAttempts) {
        setTimeout(tick, 1000);
      } else {
        setTrError('Transcript timed out');
        setTrLoading(false);
      }
    };
    tick();
    return () => {
      stop = true;
    };
  }, [transcriptJobId]);

  // Trigger text2 call when transcript text becomes available
  useEffect(() => {
    const transcript = trData?.transcript_text || '';
    if (!transcript || t2DidFetch.current) return;
    t2DidFetch.current = true;
    setT2Loading(true);
    setT2Error(null);
    fetchText2SentenceConfidence(transcript)
      .then((resp) => {
        setT2Data(resp);
        setT2Loading(false);
      })
      .catch((e: any) => {
        setT2Error(e?.message || 'Failed to load text2 analysis');
        setT2Loading(false);
      });
  }, [trData?.transcript_text]);

  return (
    <div className="min-h-screen bg-gradient-surface text-foreground flex flex-col">
      <main className="flex-1 p-4 flex flex-col items-center justify-center space-y-6 w-full">
        {/* Top: Overall confidence (centered, slightly narrower) */}
        <section className="w-full max-w-6xl">
          <div className="mx-auto w-full max-w-5xl">
            <OverallConfidenceCard result={result} />
          </div>
        </section>

        {/* Below: Audio, Text, Visual */}
        <section className="w-full max-w-6xl grid grid-cols-1 md:grid-cols-3 gap-4">
          <AudioConfidenceAnalysis result={result} />
          <TextConfidenceAnalysis
            result={result}
            transcriptApi={{ loading: trLoading, error: trError, data: trData || undefined }}
            text2Api={{ loading: t2Loading, error: t2Error, data: t2Data || undefined }}
          />
          <VisualConfidenceAnalysis result={result} />
        </section>

        <Button variant="outline" onClick={() => navigate('/record')}>Record Again</Button>
      </main>
    </div>
  );
};

export default Results;

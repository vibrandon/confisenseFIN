import React, { useMemo, useState } from "react";
import type { AnalysisResult } from "@/types/analysis";
import { CircleProgress } from "@/components/ui/circle-progress";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Accordion, AccordionContent, AccordionItem, AccordionTrigger } from "@/components/ui/accordion";
import { Separator } from "@/components/ui/separator";
import MetricTile from "@/components/MetricTile";
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from "@/components/ui/tooltip";
import { Info } from "lucide-react";

type Props = {
  result: AnalysisResult;
  analysisId?: string; // optional future hook for backend fetch
};

// Maps current result fields to an audio confidence score, while being ready
// to swap to a backend API score when available.
export const AudioConfidenceAnalysis: React.FC<Props> = ({ result }) => {
  const { score, formulaText } = useMemo(() => {
    const clamp01 = (x: number) => Math.max(0, Math.min(1, x));
    // Fallback heuristic from basic audio metrics
    const fallback = () => {
      const v = clamp01(result.audio?.rms ?? 0.5);
      const speak = clamp01(result.audio?.speakingRatio ?? 0.5);
      return { score: clamp01(0.6 * speak + 0.4 * v), formulaText: "Fallback: 0.6·speakingRatio + 0.4·volume" };
    };

    if (!result.backendAudio) return fallback();
    const { engagingTone, metrics } = result.backendAudio as any;
    const v = typeof metrics?.voiced_ratio === 'number' ? metrics.voiced_ratio : (result.audio?.speakingRatio ?? 0);
    const contSec = typeof metrics?.voiced_mean_ms === 'number' ? metrics.voiced_mean_ms / 1000 : 0;
    const contNorm = clamp01((contSec - 0.2) / (1.2 - 0.2));
    const fluency = 0.6 * contNorm + 0.4 * clamp01(v);
    const base = 0.65 * fluency + 0.35 * clamp01(engagingTone ?? 0);
    const gLow = clamp01((v - 0.40) / (0.70 - 0.40));
    const gHigh = 1 - 0.40 * clamp01((v - 0.90) / (0.98 - 0.90));
    const gVr = Math.min(gLow, gHigh);
    const lp = typeof metrics?.long_pause_prop === 'number' ? metrics.long_pause_prop : 0;
    const gLong = 1 - 0.30 * clamp01((lp - 0.20) / (0.50 - 0.20));
    const s = clamp01(base * gVr * gLong);
    const text = "Audio confidence = (0.65·fluency + 0.35·engaging tone) × gates; fluency = 0.6·norm(continuity 0.2–1.2 s) + 0.4·voiced ratio; gates reduce score if voiced ratio < 0.70 or > 0.90, and if long pauses > 20%.";
    return { score: s, formulaText: text };
  }, [result]);

  return (
    <Card>
      <CardHeader className="items-center text-center">
        <div className="flex items-center gap-2">
          <CardTitle>Audio Confidence</CardTitle>
          <TooltipProvider delayDuration={100}>
            <Tooltip>
              <TooltipTrigger asChild>
                <button
                  type="button"
                  aria-label="Audio confidence formula"
                  className="shrink-0 inline-flex h-7 w-7 items-center justify-center rounded-full p-1 text-muted-foreground hover:bg-muted focus:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                >
                  <Info className="h-4 w-4" aria-hidden="true" />
                </button>
              </TooltipTrigger>
              <TooltipContent className="max-w-sm text-xs leading-5">{formulaText}</TooltipContent>
            </Tooltip>
          </TooltipProvider>
        </div>
        <div className="mt-2 flex flex-col items-center">
          <CircleProgress value={score} size={92} thickness={12} label="Audio confidence" />
          <div className="mt-1 text-sm text-muted-foreground">Score based on tone, clarity, and engagement</div>
        </div>
      </CardHeader>
      <CardContent>
        <Accordion type="multiple" className="space-y-2">
          {/* Engaging tone */}
          <AccordionItem value="engaging-tone">
            <AccordionTrigger>Engaging tone</AccordionTrigger>
            <AccordionContent>
              <div className="flex flex-col gap-4">
                <MetricTile
                  title="Engaging tone"
                  value={`${Math.round((result.backendAudio?.engagingTone ?? 0) * 100)}%`}
                  info="Prosody‑based estimate of engaging delivery."
                  testId="audio-engaging-tone"
                />
              </div>
            </AccordionContent>
          </AccordionItem>

          <Separator className="my-1" />

          {/* Pauses & continuity */}
          <AccordionItem value="pauses-continuity">
            <AccordionTrigger>Pauses & continuity</AccordionTrigger>
            <AccordionContent>
              <div className="flex flex-col gap-4">
                {typeof result.backendAudio?.pausesContinuity === 'number' && (
                  <MetricTile
                    title="Continuity"
                    value={`${Math.round(result.backendAudio.pausesContinuity * 100)}%`}
                    info="Higher suggests fewer disruptive pauses."
                    testId="audio-continuity"
                  />
                )}
                <MetricTile
                  title="Voiced ratio"
                  value={`${Math.round((((result.backendAudio as any)?.metrics?.voiced_ratio ?? result.audio?.speakingRatio ?? 0) as number) * 100)}%`}
                  info="Proportion of time with detected speech (voiced segments)."
                  testId="audio-voiced-ratio"
                />
              </div>
            </AccordionContent>
          </AccordionItem>
        </Accordion>
      </CardContent>
    </Card>
  );
};

export default AudioConfidenceAnalysis;

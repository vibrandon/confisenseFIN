import React, { useMemo } from "react";
import type { AnalysisResult } from "@/types/analysis";
import { CircleProgress } from "@/components/ui/circle-progress";

export const OverallConfidenceCard: React.FC<{ result: AnalysisResult }>= ({ result }) => {
  const durationText = useMemo(() => {
    const sec = result.durationSec;
    if (typeof sec !== 'number' || !isFinite(sec)) return null;
    const total = Math.max(0, Math.round(sec));
    const h = Math.floor(total / 3600);
    const m = Math.floor((total % 3600) / 60);
    const s = total % 60;
    if (h > 0) return `${h}h ${m}m ${s}s`;
    if (m > 0) return `${m}m ${s}s`;
    return `${s}s`;
  }, [result.durationSec]);
  return (
    <article className="rounded-xl border bg-card p-6 shadow-soft">
      <h3 className="font-semibold text-center">Overall Confidence</h3>
      <div className="mt-4 flex flex-col items-center">
        <CircleProgress className="mb-3" value={result.confidence} size={108} thickness={12} label="Overall confidence" />
        <div className="text-sm text-muted-foreground text-center space-y-1 max-w-3xl">
          {result.question && (
            <div>Question: <span className="text-foreground">{result.question}</span></div>
          )}
          {durationText && (
            <div>Answer duration: <span className="text-foreground">{durationText}</span></div>
          )}
        </div>
      </div>
    </article>
  );
};

export default OverallConfidenceCard;

import React, { useMemo } from "react";
import type { AnalysisResult } from "@/types/analysis";
import { CircleProgress } from "@/components/ui/circle-progress";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Accordion, AccordionContent, AccordionItem, AccordionTrigger } from "@/components/ui/accordion";
import { Separator } from "@/components/ui/separator";
import MetricTile from "@/components/MetricTile";
import { GazeHeatmap } from "@/components/analysis/GazeHeatmap";

type Props = {
  result: AnalysisResult;
  analysisId?: string; // optional future hook for backend fetch
};

export const VisualConfidenceAnalysis: React.FC<Props> = ({ result }) => {
  const v = result.visual;
  const sv = result.backendVisual;
  const score = useMemo(() => {
    const face = Math.max(0, Math.min(1, v?.faceVisibleRatio ?? 0));
    const gaze = Math.max(0, Math.min(1, v?.gazeCentering ?? 0));
    return Math.max(0, Math.min(1, 0.6 * gaze + 0.4 * face));
  }, [v]);

  return (
    <Card>
      <CardHeader className="items-center text-center">
        <CardTitle>Visual Confidence</CardTitle>
        <div className="mt-2 flex flex-col items-center">
          <CircleProgress value={score} size={92} thickness={12} label="Visual confidence" />
          <div className="mt-1 text-sm text-muted-foreground">Score based on face visibility and gaze</div>
        </div>
      </CardHeader>
      <CardContent>
        <Accordion type="multiple" className="space-y-2">
          {/* Visual model summary */}
          <AccordionItem value="visual-model">
            <AccordionTrigger>Perceived confidence (model)</AccordionTrigger>
            <AccordionContent>
              {sv ? (
                <div className="flex flex-col gap-1 text-sm">
                  <div>Perceived confidence rating: {sv.visual?.perceived_confidence_percent?.toFixed?.(1) ?? '—'}%</div>
                  <div>Samples analysed: {sv.visual?.samples_used ?? 0} of {sv.visual?.samples_attempted ?? 0}</div>
                </div>
              ) : (
                <div className="text-sm text-muted-foreground">No server visual analysis available.</div>
              )}
            </AccordionContent>
          </AccordionItem>

          {/* Gaze (separate accordion) */}
          <AccordionItem value="gaze">
            <AccordionTrigger>Gaze Centering</AccordionTrigger>
            <AccordionContent>
              {sv ? (
                sv.gaze?.status === 'ok' ? (
                  <div className="flex flex-col gap-2 text-sm">
                    <div className="flex flex-col gap-1">
                      <div>Dominant gaze: {sv.gaze.dominant_zone || 'centre'}</div>
                      <div>Fixation stability: {sv.gaze.fixation_centre_percent?.toFixed?.(1) ?? '0.0'}% centred</div>
                      <div>Samples analysed: {sv.gaze.samples_used} of {sv.gaze.samples_attempted}</div>
                    </div>
                    {typeof sv.gaze.grid_w === 'number' && typeof sv.gaze.grid_h === 'number' && Array.isArray(sv.gaze.counts) && (
                      <GazeHeatmap
                        grid_w={sv.gaze.grid_w!}
                        grid_h={sv.gaze.grid_h!}
                        counts={sv.gaze.counts!}
                        mean_xy={sv.gaze.mean_xy as any}
                        debug={Boolean(new URLSearchParams(window.location.search).get('debug'))}
                        emptyReason={sv.gaze.message}
                      />
                    )}
                  </div>
                ) : (
                  <div className="flex flex-col gap-1 text-sm">
                    <div>No usable gaze frames{sv.gaze?.message ? `: ${sv.gaze.message}` : ''}</div>
                    <div>Samples analysed: 0 of {sv.gaze?.samples_attempted ?? sv.visual?.samples_attempted ?? 0}</div>
                  </div>
                )
              ) : (
                <div className="text-sm text-muted-foreground">No server visual analysis available.</div>
              )}
            </AccordionContent>
          </AccordionItem>

          <Separator className="my-1" />

          {/* Face visibility & gaze centering */}
          <AccordionItem value="face-gaze">
            <AccordionTrigger>Face visibility & gaze centering</AccordionTrigger>
            <AccordionContent>
              <div className="flex flex-col gap-4">
                <MetricTile
                  title="Face visibility"
                  value={`${Math.round((v?.faceVisibleRatio ?? 0) * 100)}%`}
                  info="Proportion of frames with the face detected."
                  testId="visual-face-visibility"
                />
                <MetricTile
                  title="Gaze centering"
                  value={`${Math.round((v?.gazeCentering ?? 0) * 100)}%`}
                  info="How often gaze is near the frame centre."
                  testId="visual-gaze-centering"
                  footnote={`Frames analyzed: ${(v?.gazeSamples?.length ?? 0)}`}
                />
              </div>
            </AccordionContent>
          </AccordionItem>

          {/* Visual debug panel (only when ?debug=1 and frames are present) */}
          {(() => {
            const debug = new URLSearchParams(window.location.search).get('debug');
            const frames = (sv?.visual as any)?.frames as any[] | undefined;
            const notes = (sv?.visual as any)?.notes as string[] | undefined;
            if (!debug || !frames || frames.length === 0) return null;
            return (
              <AccordionItem value="visual-debug">
                <AccordionTrigger>Visual debug</AccordionTrigger>
                <AccordionContent>
                  <div className="flex flex-col gap-3">
                    <div className="text-sm text-muted-foreground">Darker areas mark where your gaze rested the most.</div>
                    {sv?.gaze?.status === 'ok' && typeof sv.gaze.grid_w === 'number' && typeof sv.gaze.grid_h === 'number' && Array.isArray(sv.gaze.counts) && (
                      <GazeHeatmap grid_w={sv.gaze.grid_w!} grid_h={sv.gaze.grid_h!} counts={sv.gaze.counts!} mean_xy={sv.gaze.mean_xy as any} />
                    )}
                    {Array.isArray(notes) && notes.length > 0 && (
                      <div className="text-xs text-muted-foreground">Notes: {notes.join(' · ')}</div>
                    )}
                    <div className="max-h-64 overflow-auto border rounded-md">
                      <table className="w-full text-xs">
                        <thead className="sticky top-0 bg-background">
                          <tr className="text-left">
                            <th className="p-2">#</th>
                            <th className="p-2">face</th>
                            <th className="p-2">det</th>
                            <th className="p-2">bbox</th>
                            <th className="p-2">raw</th>
                            <th className="p-2">0–10</th>
                            <th className="p-2">reason</th>
                          </tr>
                        </thead>
                        <tbody>
                          {frames.map((fr) => (
                            <tr key={fr.i} className="border-t">
                              <td className="p-2">{fr.i}</td>
                              <td className="p-2">{fr.face ? '✓' : '—'}</td>
                              <td className="p-2">{fr.det_conf?.toFixed?.(2) ?? ''}</td>
                              <td className="p-2">{fr.bbox ? `[${fr.bbox.join(',')}]` : ''}</td>
                              <td className="p-2">{typeof fr.score_raw === 'number' ? fr.score_raw.toFixed(3) : ''}</td>
                              <td className="p-2">{typeof fr.score_0_10 === 'number' ? fr.score_0_10.toFixed(2) : ''}</td>
                              <td className="p-2">{fr.reason || ''}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                </AccordionContent>
              </AccordionItem>
            );
          })()}

          {/* Visual details (optional) */}
          {/* Add when additional visual metadata is available */}
        </Accordion>
      </CardContent>
    </Card>
  );
};

export default VisualConfidenceAnalysis;

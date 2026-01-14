import React, { useMemo, useState } from "react";
import type { AnalysisResult } from "@/types/analysis";
import { CircleProgress } from "@/components/ui/circle-progress";
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from "@/components/ui/tooltip";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Accordion, AccordionContent, AccordionItem, AccordionTrigger } from "@/components/ui/accordion";
import { ScrollArea } from "@/components/ui/scroll-area";
import { Separator } from "@/components/ui/separator";
import { Badge } from "@/components/ui/badge";
import type { Text2Response, Text2Sentence } from "@/services/text2Service";
import MetricTile from "@/components/MetricTile";
import { formatSentimentLines } from "@/lib/formatSentimentBreakdown";
import { Info } from "lucide-react";
import {
  splitSentences,
  tokenize,
  estimateSyllables,
  calcAvgSentenceLen,
  calcTTR,
  calcLexDensity,
  calcFleschReadingEase,
  countModals,
  calcDisfluencyRatio,
} from "@/lib/textMetrics";

type TranscriptApiData = {
  transcript_text: string;
  sentiment_analysis_results: { text: string; sentiment: string; start: number; end: number; confidence: number; speaker?: string }[];
  totals?: { words?: number; sentences?: number; duration_secs?: number | null };
};

type Props = {
  result: AnalysisResult;
  transcriptApi?: { loading: boolean; error?: string | null; data?: TranscriptApiData };
  analysisId?: string; // optional future hook for backend fetch
  text2Api?: { loading: boolean; error?: string | null; data?: Text2Response };
};

// Configurable word/phrase lists (case-insensitive, word-boundary aware)
export const FILLERS = [
  "uh", "um", "erm", "er", "like", "you know", "kinda", "sorta", "basically", "actually", "literally", "well", "so", "hmm", "ah", "uh-huh", "uh‑huh", "mm-hmm", "mm‑hmm",
];
export const HEDGES = [
  "maybe", "perhaps", "probably", "possibly", "i think", "i guess", "i feel like", "it seems", "it appears", "i'm not sure", "i’m not sure", "sort of", "kind of", "might", "could", "would", "tends to", "usually", "typically",
];

// Stopwords and modal lists (tunable). Keep here (component-level) per requirements.
export const STOPWORDS: string[] = [
  "a","an","the","and","or","but","if","then","else","when","while","at","by","for","from","in","into","of","on","onto","off","out","over","to","up","with","as","is","am","are","was","were","be","been","being","do","does","did","doing","have","has","had","having","i","you","he","she","it","we","they","me","him","her","them","my","your","his","its","our","their","mine","yours","hers","ours","theirs","this","that","these","those","there","here","not","no","so","very","just","also","than","too","can","will","should","would","could","may","might"
];

export const MODAL_VERBS: string[] = [
  "can", "could", "may", "might", "must", "shall", "should", "will", "would", "ought"
];

export const MODAL_PHRASES: string[] = [
  "need to", "have to"
];

type LexType = 'filler' | 'hedge' | 'text';

function normalizeToken(t: string) {
  // Normalise curly quotes and hyphen variants, lower-case and trim leading/trailing punct except apostrophes
  const unify = t
    .replace(/[\u2019\u2018]/g, "'")
    .replace(/[\u2010-\u2015\u2212\uFE58\uFE63\uFF0D]/g, "-");
  return unify.replace(/^[^\w']+|[^\w']+$/g, '').toLowerCase();
}

function tokenizeBySpace(text: string) {
  const parts: { raw: string; norm: string }[] = [];
  const tokens = text.split(/(\s+)/); // keep spaces as separators
  for (const tok of tokens) {
    if (tok.trim() === '') {
      parts.push({ raw: tok, norm: tok });
    } else {
      parts.push({ raw: tok, norm: normalizeToken(tok) });
    }
  }
  return parts;
}

function buildPhraseList(list: string[]): string[][] {
  return list
    .map((p) => p.toLowerCase().split(/\s+/))
    .sort((a, b) => b.length - a.length); // longest-first to avoid double counting
}

function highlightLexical(text: string) {
  const tokens = tokenizeBySpace(text);
  const fillers = buildPhraseList(FILLERS);
  const hedges = buildPhraseList(HEDGES);
  const out: { text: string; type: LexType }[] = [];
  let i = 0;
  let fillerCount = 0; // occurrences
  let hedgeCount = 0; // occurrences
  let fillerTokenCount = 0; // matched word tokens count
  let hedgeTokenCount = 0; // matched word tokens count

  const countWords = (s: string) => {
    // Count tokens by splitting on whitespace & punctuation; keep apostrophes inside words
    const m = s.match(/[\p{L}\p{N}']+/gu) || [];
    return m.length;
  };

  while (i < tokens.length) {
    // Only try matching at word tokens
    if (tokens[i].raw.trim() === '' || !tokens[i].norm) {
      out.push({ text: tokens[i].raw, type: 'text' });
      i += 1;
      continue;
    }

    let matched = false;
    // Try fillers first (longest-first)
    for (const phrase of fillers) {
      let ok = true;
      let j = 0;
      let captured = '';
      let k = i;
      while (j < phrase.length && k < tokens.length) {
        if (tokens[k].raw.trim() === '') {
          captured += tokens[k].raw;
          k += 1;
          continue;
        }
        if (tokens[k].norm !== phrase[j]) { ok = false; break; }
        captured += tokens[k].raw;
        j += 1;
        k += 1;
      }
      if (ok && j === phrase.length) {
        out.push({ text: captured, type: 'filler' });
        fillerCount += 1;
        fillerTokenCount += countWords(captured);
        i = k;
        matched = true;
        break;
      }
    }
    if (matched) continue;

    // Try hedges
    for (const phrase of hedges) {
      let ok = true;
      let j = 0;
      let captured = '';
      let k = i;
      while (j < phrase.length && k < tokens.length) {
        if (tokens[k].raw.trim() === '') {
          captured += tokens[k].raw;
          k += 1;
          continue;
        }
        if (tokens[k].norm !== phrase[j]) { ok = false; break; }
        captured += tokens[k].raw;
        j += 1;
        k += 1;
      }
      if (ok && j === phrase.length) {
        out.push({ text: captured, type: 'hedge' });
        hedgeCount += 1;
        hedgeTokenCount += countWords(captured);
        i = k;
        matched = true;
        break;
      }
    }
    if (matched) continue;

    // Not matched: push current token as text
    out.push({ text: tokens[i].raw, type: 'text' });
    i += 1;
  }
  return { parts: out, fillerCount, hedgeCount, fillerTokenCount, hedgeTokenCount };
}

// Returns highlighted nodes and metrics for filler/hedging words in a transcript
function getFillerHedgeHighlights(transcript: string): { highlightedNodes: React.ReactNode[]; fillerCount: number; hedgeCount: number; fillerPct: number; hedgePct: number } {
  const { parts, fillerTokenCount, hedgeTokenCount } = highlightLexical(transcript);
  const totalTokens = (transcript.match(/[\p{L}\p{N}']+/gu) || []).length || 1; // avoid divide-by-zero
  const fillerPct = (fillerTokenCount / totalTokens) * 100;
  const hedgePct = (hedgeTokenCount / totalTokens) * 100;

  const nodes: React.ReactNode[] = [];
  parts.forEach((p, idx) => {
    if (p.type === 'text') {
      nodes.push(<span key={idx}>{p.text}</span>);
    } else if (p.type === 'filler') {
      nodes.push(
        <Tooltip key={idx}>
          <TooltipTrigger asChild>
            <span tabIndex={0} className="bg-amber-500/20 text-foreground rounded px-0.5 cursor-help focus:outline-none focus:ring-2 focus:ring-ring">
              {p.text}
            </span>
          </TooltipTrigger>
          <TooltipContent className="text-xs">Filler: {p.text}</TooltipContent>
        </Tooltip>
      );
    } else if (p.type === 'hedge') {
      nodes.push(
        <Tooltip key={idx}>
          <TooltipTrigger asChild>
            <span tabIndex={0} className="bg-sky-500/20 text-foreground rounded px-0.5 cursor-help focus:outline-none focus:ring-2 focus:ring-ring">
              {p.text}
            </span>
          </TooltipTrigger>
          <TooltipContent className="text-xs">Hedge: {p.text}</TooltipContent>
        </Tooltip>
      );
    }
  });

  return { highlightedNodes: nodes, fillerCount: fillerTokenCount, hedgeCount: hedgeTokenCount, fillerPct, hedgePct };
}

// Text confidence based on transcript metrics and optional sentiment.
export const TextConfidenceAnalysis: React.FC<Props> = ({ result, transcriptApi, text2Api }) => {
  const { text } = result;

  const apiTranscript = transcriptApi?.data?.transcript_text || '';
  const apiSentences = transcriptApi?.data?.sentiment_analysis_results || [];

  // Normalize text2 sentences' probs: ensure keys exist; treat missing as 0
  const text2 = text2Api?.data || undefined;
  const text2Sentences: Text2Sentence[] = useMemo(() => {
    const items = text2?.sentences || [];
    return items.map((it) => {
      if (it.probs) {
        const p = it.probs || {};
        const probs = {
          confident: typeof p.confident === 'number' ? p.confident : 0,
          neutral: typeof p.neutral === 'number' ? p.neutral : 0,
          ['not confident']: typeof p['not confident'] === 'number' ? p['not confident'] : 0,
        } as Text2Sentence['probs'];
        return { ...it, probs };
      }
      return { ...it, probs: undefined };
    });
  }, [text2?.sentences]);

  // Precompute lexical highlights and linguistic metrics used in scoring
  const fillerHedge = useMemo(() => getFillerHedgeHighlights(apiTranscript), [apiTranscript]);

  const ling = useMemo(() => {
    if (!apiTranscript || !apiTranscript.trim()) {
      return {
        totalWords: 0,
        sentenceCount: 0,
        avgSentenceLen: 0,
        ttr: 0,
        lexDensity: 0,
        flesch: 0,
        modalCount: 0,
        modalRate: 0,
      };
    }
    const sentences = splitSentences(apiTranscript);
    const tokens = tokenize(apiTranscript);
    const totalWords = tokens.length;
    const sentenceCount = sentences.length || 0;
    const stopSet = new Set(STOPWORDS.map((s) => s.toLowerCase()));

    const avgSentenceLen = calcAvgSentenceLen(totalWords, Math.max(1, sentenceCount));
    const ttr = calcTTR(tokens);
    const lexDensity = calcLexDensity(tokens, stopSet);
    const syllables = tokens.reduce((acc, w) => acc + estimateSyllables(w), 0);
    const flesch = calcFleschReadingEase(totalWords || 1, Math.max(1, sentenceCount), Math.max(1, syllables));
    const modalCount = countModals(tokens, MODAL_VERBS, MODAL_PHRASES);
    const modalRate = totalWords ? modalCount / totalWords : 0;

    return { totalWords, sentenceCount, avgSentenceLen, ttr, lexDensity, flesch, modalCount, modalRate };
  }, [apiTranscript]);

  // Compute overall text confidence (0–1) using sentence model + heuristics.
  const { score, formulaText } = useMemo(() => {
    const clamp01 = (x: number) => Math.max(0, Math.min(1, x));

    // If we lack transcript/sentences, fall back to legacy basic pacing+filler heuristic
    const legacy = () => {
      let base = 0.6;
      if (text) {
        const wpm = Math.max(0, Math.min(220, text.wpm || 0));
        const wpmScore = wpm / 220; // 0..1
        const filler = Math.max(0, Math.min(1, 1 - (text.fillerWordCount ?? 0) / 10));
        base = Math.max(0, Math.min(1, 0.75 * wpmScore + 0.25 * filler));
      }
      return { score: base, formulaText: "Fallback: 0.75·WPM_norm + 0.25·(1 − fillers/10)" };
    };

    const items = text2?.sentences || [];
    const S = typeof text2?.mean_score_0_1 === 'number' && !Number.isNaN(text2.mean_score_0_1)
      ? text2.mean_score_0_1
      : (items.length ? items.reduce((a, b) => a + (b.score_0_1 || 0), 0) / items.length : NaN);
    if (!Number.isFinite(S) || !transcriptApi?.data?.transcript_text) {
      return legacy();
    }

    // Lexical highlights and linguistic metrics already computed above
    const totalWords = ling.totalWords || 0;
    if (totalWords <= 0) return legacy();

    const rf = (fillerHedge.fillerCount / totalWords) * 100; // per 100 words
    const rh = (fillerHedge.hedgeCount / totalWords) * 100;
    const fillers_0_1 = clamp01(1 - 0.0125 * rf);
    const hedges_0_1 = clamp01(1 - 0.01 * rh);
    const fluency_0_1 = 0.5 * fillers_0_1 + 0.5 * hedges_0_1;

    const readability_0_1 = clamp01(((ling.flesch || 0) - 30) / 60);
    const lexDensity = ling.lexDensity || 0; // ~ content_words / total_words
    const lexical_density_0_1 = clamp01(1 - Math.abs(lexDensity - 0.55) / 0.10);
    const sentence_length_0_1 = clamp01(1 - Math.abs((ling.avgSentenceLen || 0) - 18.5) / 6.5);

    const base = 0.65 * S + 0.15 * fluency_0_1 + 0.10 * readability_0_1 + 0.05 * lexical_density_0_1 + 0.05 * sentence_length_0_1;
    const g_len = clamp01((ling.sentenceCount || 0) / 3);
    const g_disfl = clamp01((rf + rh) > 20 ? 0.5 : 1.0);
    const combined = clamp01(base * g_len * g_disfl);

    const formula = "Text confidence = 0.65·S + 0.15·fluency + 0.10·readability + 0.05·lexical density + 0.05·sentence length, then × gates. S = mean sentence confidence (0–1). Fluency from fillers/hedges per 100 words. Readability maps FRE 30–90 → 0–1. Gates: sentence_count/3 and 0.5 if disfluency > 20/100 words.";
    return { score: combined, formulaText: formula };
  // deps include objects used internally
  }, [text, text2?.mean_score_0_1, text2?.sentences, transcriptApi?.data?.transcript_text, fillerHedge.fillerCount, fillerHedge.hedgeCount, ling.totalWords, ling.flesch, ling.lexDensity, ling.avgSentenceLen, ling.sentenceCount]);

  // Sentiment summary counts
  const sentimentCounts = useMemo(() => {
    let p = 0, n = 0, z = 0;
    for (const s of apiSentences) {
      const lab = (s.sentiment || '').toUpperCase();
      if (lab === 'POSITIVE') p += 1; else if (lab === 'NEGATIVE') n += 1; else z += 1;
    }
    return { p, z, n };
  }, [apiSentences]);

  // Accordion open tracking for lazy-mounting heavy sections
  const [opened, setOpened] = useState<{ [k: string]: boolean }>({});
  const markOpened = (key: string, open: boolean) => {
    if (open) setOpened((o) => ({ ...o, [key]: true }));
  };
  // (ling and fillerHedge defined above)

  return (
    <Card>
      <CardHeader className="items-center text-center">
        <div className="flex items-center gap-2">
          <CardTitle>Text Confidence</CardTitle>
          <TooltipProvider delayDuration={100}>
            <Tooltip>
              <TooltipTrigger asChild>
                <button
                  type="button"
                  aria-label="Text confidence formula"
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
          <CircleProgress value={score} size={92} thickness={12} label="Text confidence" />
          <div className="mt-1 text-sm text-muted-foreground">Blends sentence model, fluency, readability, density, and length</div>
        </div>
      </CardHeader>
      <CardContent>
        <Accordion type="multiple" className="space-y-2">
          {/* Transcript (full) */}
          <AccordionItem value="transcript" onOpenChange={(o) => markOpened('transcript', o)}>
            <AccordionTrigger>Transcript (full)</AccordionTrigger>
            <AccordionContent>
              {transcriptApi?.loading && (
                <div className="space-y-3 animate-pulse" aria-busy>
                  <div className="h-4 w-40 bg-muted rounded" />
                  <div className="h-24 bg-muted rounded" />
                </div>
              )}
              {transcriptApi?.error && (
                <div className="rounded-md border border-destructive/40 bg-destructive/10 p-3 text-sm" role="alert">
                  Failed to load transcript: {transcriptApi.error}
                </div>
              )}
              {!!apiTranscript && (
                <ScrollArea className="max-h-[300px] rounded-md border p-3">
                  <p className="text-sm leading-6 whitespace-pre-wrap text-muted-foreground">{apiTranscript}</p>
                </ScrollArea>
              )}
            </AccordionContent>
          </AccordionItem>
<Separator className="my-1" />

          {/* Sentence-level confidence analysis (text2) */}
          <AccordionItem value="text2" onOpenChange={(o) => markOpened('text2', o)}>
            <AccordionTrigger>Sentence-level confidence analysis</AccordionTrigger>
            <AccordionContent>
              {text2Api?.loading && (
                <div className="space-y-3 animate-pulse" aria-busy>
                  <div className="h-4 w-72 bg-muted rounded" />
                  <div className="h-40 bg-muted rounded" />
                </div>
              )}
              {text2Api?.error && (
                <div className="rounded-md border border-destructive/40 bg-destructive/10 p-3 text-sm" role="alert">
                  Couldn’t load sentence‑level analysis. Please try again.
                </div>
              )}
              {text2 && (
                <div className="flex flex-col gap-4">
                  <MetricTile
                    title="Sentence‑level confidence average"
                    value={text2.mean_score_0_1.toFixed(3)}
                    info="Mean of per‑sentence confidence scores (0–1)."
                    testId="sentence-avg-tile"
                  />
                  <ScrollArea className="max-h-[300px] rounded-md border">
                    <TooltipProvider>
                      <div className="divide-y">
                        {text2Sentences.map((s, idx) => (
                          <div key={idx} className="px-3 py-2 text-sm hover:bg-muted/40">
                            <div className="flex items-start justify-between gap-3">
                              <Tooltip>
                                <TooltipTrigger asChild>
                                  <div className="flex-1 leading-6 whitespace-pre-wrap text-foreground cursor-help">
                                    {s.sentence}
                                  </div>
                                </TooltipTrigger>
                                <TooltipContent className="text-xs">
                                  <div>Label: <span className="font-medium">{s.label}</span></div>
                                  <div>Confidence (0–1): <span className="font-medium">{s.score_0_1.toFixed(3)}</span></div>
                                  {s.probs && (
                                    <div className="mt-1">
                                      <div>Class probabilities:</div>
                                      <div>confident: {Number(s.probs?.confident ?? 0).toFixed(3)}</div>
                                      <div>neutral: {Number(s.probs?.neutral ?? 0).toFixed(3)}</div>
                                      <div>not confident: {Number(s.probs?.['not confident'] ?? 0).toFixed(3)}</div>
                                    </div>
                                  )}
                                </TooltipContent>
                              </Tooltip>
                              <Badge className="shrink-0">{s.label}</Badge>
                            </div>
                            <div className="mt-1 text-right text-xs text-muted-foreground">{s.score_0_1.toFixed(3)}</div>
                          </div>
                        ))}
                      </div>
                    </TooltipProvider>
                  </ScrollArea>
                </div>
              )}
            </AccordionContent>
          </AccordionItem>
                      <Separator className="my-1" />

          {/* Linguistic metrics */}
          <AccordionItem value="linguistic-metrics" onOpenChange={(o) => markOpened('linguistic-metrics', o)}>
            <AccordionTrigger>Linguistic metrics</AccordionTrigger>
            <AccordionContent>
              {transcriptApi?.loading ? (
                <div className="space-y-3 animate-pulse" aria-busy>
                  <div className="h-4 w-52 bg-muted rounded" />
                  <div className="flex flex-col gap-4">
                    <div className="h-20 bg-muted rounded" />
                    <div className="h-20 bg-muted rounded" />
                    <div className="h-20 bg-muted rounded" />
                  </div>
                </div>
              ) : !apiTranscript ? (
                <div className="text-sm text-muted-foreground">No transcript available.</div>
              ) : (
                <TooltipProvider>
                  <div className="flex flex-col gap-4">
                    <MetricTile
                      title="Average sentence length"
                      value={ling.avgSentenceLen.toFixed(1)}
                      subtitle={
                        ling.avgSentenceLen < 12
                          ? 'Concise'
                          : ling.avgSentenceLen <= 20
                            ? 'Balanced'
                            : 'Consider shorter sentences for clarity'
                      }
                      info="Average number of words per sentence. Shorter is often clearer."
                      testId="metric-avg-sent-len"
                    />
                    <MetricTile
                      title="Lexical diversity (TTR)"
                      value={ling.ttr.toFixed(3)}
                      subtitle={ling.ttr < 0.35 ? 'Repetitive' : ling.ttr <= 0.55 ? 'Typical' : 'Rich vocabulary'}
                      info="Unique words divided by total words. Higher = more varied vocabulary."
                      testId="metric-ttr"
                    />
                    <MetricTile
                      title="Lexical density"
                      value={ling.lexDensity.toFixed(3)}
                      subtitle={ling.lexDensity < 0.45 ? 'Light on information' : ling.lexDensity <= 0.6 ? 'Balanced' : 'Dense/technical'}
                      info="Content words divided by total words. Higher = more information‑dense phrasing."
                      testId="metric-lex-density"
                    />
                    <MetricTile
                      title="Readability (FRE)"
                      value={Math.round(ling.flesch).toString()}
                      subtitle={ling.flesch >= 90 ? 'Very easy' : ling.flesch >= 60 ? 'Standard' : ling.flesch >= 30 ? 'Difficult' : 'Very difficult'}
                      info="Flesch Reading Ease. 60–70 is standard; lower is more complex."
                      testId="metric-fre"
                    />
                    <MetricTile
                      title="Modal verbs"
                      value={ling.modalCount}
                      subtitle={`Rate: ${ling.modalRate.toFixed(3)}`}
                      info="Count and rate of modal verbs (might/could/should). Higher can imply caution."
                      testId="metric-modal-verbs"
                      footnote="All metrics computed from transcript only. No audio timing used."
                    />
                  </div>
                </TooltipProvider>
              )}
            </AccordionContent>
          </AccordionItem>
            
          <Separator className="my-1" />
          {/* Filler & hedging words */}
          <AccordionItem value="lexical" onOpenChange={(o) => markOpened('lexical', o)}>
            <AccordionTrigger>Filler & hedging words</AccordionTrigger>
            <AccordionContent>
              {transcriptApi?.loading && (
                <div className="space-y-3 animate-pulse" aria-busy>
                  <div className="h-4 w-40 bg-muted rounded" />
                  <div className="h-24 bg-muted rounded" />
                </div>
              )}
              {transcriptApi?.error && (
                <div className="rounded-md border border-destructive/40 bg-destructive/10 p-3 text-sm" role="alert">
                  Failed to load transcript: {transcriptApi.error}
                </div>
              )}
              {!!apiTranscript && (
                <div className="space-y-3">
                  {/* Legend and highlighted transcript first */}
                  <div className="flex items-center gap-3 text-xs">
                    <Badge className="bg-amber-500/20 text-amber-700 dark:text-amber-300 border border-amber-500/30">Filler</Badge>
                    <Badge className="bg-sky-500/20 text-sky-700 dark:text-sky-300 border border-sky-500/30">Hedge</Badge>
                  </div>
                  <TooltipProvider>
                    <ScrollArea className="max-h-[300px] rounded-md border p-3">
                      <div className="text-sm leading-6 whitespace-pre-wrap text-foreground">
                        {fillerHedge.highlightedNodes}
                      </div>
                    </ScrollArea>
                  </TooltipProvider>

                  {/* Metrics below transcript, stacked */}
                  {(() => {
                    const ratio = calcDisfluencyRatio(fillerHedge.fillerCount, fillerHedge.hedgeCount, ling.totalWords);
                    const pct = ratio * 100;
                    const label = pct < 3 ? 'Good' : pct < 8 ? 'Moderate' : 'High';
                    return (
                      <div className="flex flex-col gap-4">
                        <MetricTile
                          title="Total filler words"
                          value={fillerHedge.fillerCount}
                          subtitle={`${fillerHedge.fillerPct.toFixed(1)}% of tokens`}
                          info="Count of fillers like ‘um’, ‘uh’, ‘like’."
                          testId="metric-total-filler"
                        />
                        <MetricTile
                          title="Total hedging words"
                          value={fillerHedge.hedgeCount}
                          subtitle={`${fillerHedge.hedgePct.toFixed(1)}% of tokens`}
                          info="Hedge phrases like ‘I think’, ‘maybe’, ‘might’."
                          testId="metric-total-hedge"
                        />
                        <MetricTile
                          title="Disfluency ratio"
                          value={`${pct.toFixed(1)}%`}
                          subtitle={label}
                          info="(filler + hedging) ÷ total words; lower implies smoother delivery."
                          testId="metric-disfluency-ratio"
                        />
                      </div>
                    );
                  })()}
                </div>
              )}
            </AccordionContent>
          </AccordionItem>

          <Separator className="my-1" />

          {/* Sentiment analysis */}
          <AccordionItem value="sentiment" onOpenChange={(o) => markOpened('sentiment', o)}>
            <AccordionTrigger>Sentiment analysis</AccordionTrigger>
            <AccordionContent>
              {transcriptApi?.loading && (
                <div className="space-y-3 animate-pulse" aria-busy>
                  <div className="h-4 w-40 bg-muted rounded" />
                  <div className="h-24 bg-muted rounded" />
                </div>
              )}
              {transcriptApi?.error && (
                <div className="rounded-md border border-destructive/40 bg-destructive/10 p-3 text-sm" role="alert">
                  Failed to load transcript: {transcriptApi.error}
                </div>
              )}
              {!!apiSentences.length && (
                <div className="space-y-2">
                  <div className="flex items-center justify-center gap-6 text-xs">
                    <div className="flex items-center gap-3">
                      <span className="inline-flex items-center gap-1"><span className="inline-block w-2 h-2 rounded-full bg-green-600" /> Positive</span>
                      <span className="inline-flex items-center gap-1"><span className="inline-block w-2 h-2 rounded-full bg-gray-500" /> Neutral</span>
                      <span className="inline-flex items-center gap-1"><span className="inline-block w-2 h-2 rounded-full bg-red-600" /> Negative</span>
                    </div>
                    <span className="text-muted-foreground" title="Positive | Neutral | Negative">
                      {sentimentCounts.p}|{sentimentCounts.z}|{sentimentCounts.n}
                    </span>
                  </div>
                  {/* Sentiment breakdown lines */}
                  {(() => {
                    const lines = formatSentimentLines({
                      positive: sentimentCounts.p,
                      neutral: sentimentCounts.z,
                      negative: sentimentCounts.n,
                    })
                    return (
                      <div className="mt-2 text-sm text-muted-foreground text-left">
                        <div className="mb-0.5">Your answer had:</div>
                        {lines.map((l, i) => (
                          <div key={i}>{l}</div>
                        ))}
                      </div>
                    )
                  })()}
                  <ScrollArea className="max-h-[300px] rounded-md border p-3">
                    <div className="text-sm leading-relaxed space-y-1">
                      {apiSentences.map((s, idx) => {
                        const lab = (s.sentiment || '').toUpperCase();
                        const color = lab === 'POSITIVE' ? 'text-green-700 dark:text-green-400 bg-green-500/10' : lab === 'NEGATIVE' ? 'text-red-700 dark:text-red-400 bg-red-500/10' : 'text-muted-foreground bg-muted/30';
                        const aria = lab === 'POSITIVE' ? 'Positive sentence' : lab === 'NEGATIVE' ? 'Negative sentence' : 'Neutral sentence';
                        return (
                          <div key={idx} aria-label={aria} className={`px-2 py-1 rounded ${color}`}>
                            {s.text}
                          </div>
                        );
                      })}
                    </div>
                  </ScrollArea>
                </div>
              )}
            </AccordionContent>
          </AccordionItem>
        </Accordion>
      </CardContent>
    </Card>
  );
};

export default TextConfidenceAnalysis;

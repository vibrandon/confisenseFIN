import { getApiBase } from '@/utils/api';

export type Text2Sentence = {
  index?: number;
  sentence: string;
  label: 'confident' | 'neutral' | 'not confident';
  score_0_1: number;
  probs?: { [k in 'confident' | 'neutral' | 'not confident']?: number };
};

export type Text2Response = {
  model: 'text2';
  mean_score_0_1: number;
  sentences: Text2Sentence[];
};

export async function fetchText2SentenceConfidence(transcript: string): Promise<Text2Response> {
  const url = `${getApiBase()}/text2/sentence-confidence`;
  const res = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ transcript }),
  });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try { const j = await res.json(); if (j?.detail) detail = j.detail; } catch {}
    throw new Error(`text2 error: ${detail}`);
  }
  return res.json();
}


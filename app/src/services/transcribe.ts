export type WordChunk = { text: string; timestamp: [number, number] };
export type SentimentSentence = {
  text: string;
  label: "positive" | "neutral" | "negative" | string;
  confidence?: number | null;
  timestamp: [number, number];
};
export type SentimentPayload = {
  sentences: SentimentSentence[];
  overall?: { label: string; distribution?: Record<string, number>; score?: number };
};
export type TranscriptPayload = {
  text: string;
  chunks: WordChunk[];
  srt: string;
  sentiment?: SentimentPayload;
};

// Local stub: returns a short placeholder transcript and SRT.
export async function transcribeVideo(file: File): Promise<TranscriptPayload> {
  const name = file?.name?.replace(/\.[^.]+$/, "") || "recording";
  const text = `Transcription is not connected. Placeholder for \"${name}\".`;
  const srt = `1\n00:00:00,000 --> 00:00:03,000\n${text}\n`;
  const chunks: WordChunk[] = text.split(/\s+/).map((w, i) => ({ text: w, timestamp: [i * 0.3, i * 0.3 + 0.3] }));
  return { text, chunks, srt };
}

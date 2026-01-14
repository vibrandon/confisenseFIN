export type StepStatus = 'idle' | 'running' | 'done' | 'error';

export interface GazeSample {
  x: number; // normalized 0..1 left->right
  y: number; // normalized 0..1 top->bottom
  t: number; // epoch ms
}

export interface AudioMetrics {
  rms: number; // 0..1 average volume
  speakingRatio: number; // 0..1 portion of frames above threshold
}

export interface VisualMetrics {
  faceVisibleRatio: number; // 0..1 portion of frames a face was detected
  gazeCentering: number; // 0..1 closeness of gaze to center
  gazeSamples: GazeSample[];
}

export interface TextMetrics {
  transcript: string;
  wpm: number; // words per minute
  fillerWordCount: number;
}

export type SentimentSentence = {
  text: string;
  label: "positive" | "neutral" | "negative" | string;
  confidence?: number | null;
  timestamp?: [number, number];
};

export type SentimentPayload = {
  sentences: SentimentSentence[];
  overall?: { label: string; distribution?: Record<string, number>; score?: number };
};

export type TranscriptSummary = {
  text: string;
  srt: string;
  sentiment?: SentimentPayload;
};

export interface AnalysisResult {
  audio: AudioMetrics;
  visual: VisualMetrics;
  text?: TextMetrics;
  transcript?: TranscriptSummary;
  backendAudio?: {
    engagingTone: number; // 0..1
    pausesContinuity: number; // 0..1
    /** Optional backend overall audio confidence (0..1). */
    audioConfidence?: number;
    /** Optional full speech-dynamics metrics for client-side calculations. */
    metrics?: Record<string, number>;
  };
  /** Optional server-side visual inference summary. */
  backendVisual?: {
    status: 'ok' | 'error';
    visual: {
      perceived_confidence_percent?: number;
      samples_attempted: number;
      samples_used: number;
    };
    gaze: {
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
    };
  };
  confidence: number; // overall score 0..1
  createdAt: string;
  /** Total answer duration in seconds, if known. */
  durationSec?: number;
  /** The interview question prompt the user answered. */
  question?: string;
}

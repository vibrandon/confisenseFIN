// Lightweight client-side text metrics helpers
// All functions are pure and guard against divide-by-zero.

export function splitSentences(text: string): string[] {
  if (!text) return [];
  // Split on sentence-ending punctuation. We only need counts, so we don’t preserve punctuation.
  return text
    .split(/[.!?]+/)
    .map((s) => s.trim())
    .filter(Boolean);
}

export function tokenize(text: string): string[] {
  if (!text) return [];
  // Unicode-aware word matcher; keeps apostrophes inside tokens.
  const m = text.match(/\b[\p{L}\p{N}']+\b/gu) || [];
  return m;
}

export function estimateSyllables(word: string): number {
  if (!word) return 0;
  const w = word.toLowerCase();
  // Remove non-letters for counting purposes
  const cleaned = w.replace(/[^a-z]/g, "");
  if (!cleaned) return 0;
  // Basic heuristic: count vowel groups, minus silent trailing 'e'
  const vowels = cleaned.match(/[aeiouy]+/g) || [];
  let count = vowels.length;
  if (cleaned.endsWith("e")) count -= 1;
  // Handle words like "table" (le ending) – add back if ends with consonant + le
  if (/[^aeiouy]le$/.test(cleaned)) count += 1;
  // Ensure at least 1 syllable
  return Math.max(1, count);
}

export function calcAvgSentenceLen(totalWords: number, sentenceCount: number): number {
  if (!totalWords || !sentenceCount) return 0;
  return totalWords / sentenceCount;
}

export function calcTTR(tokens: string[]): number {
  const total = tokens.length;
  if (!total) return 0;
  const uniq = new Set(tokens.map((t) => t.toLowerCase())).size;
  return uniq / total;
}

export function calcLexDensity(tokens: string[], stopwords: Set<string>): number {
  const total = tokens.length;
  if (!total) return 0;
  const content = tokens.reduce((acc, t) => acc + (stopwords.has(t.toLowerCase()) ? 0 : 1), 0);
  return content / total;
}

export function calcFleschReadingEase(totalWords: number, sentenceCount: number, syllables: number): number {
  if (!totalWords || !sentenceCount || !syllables) return 0;
  // FRE = 206.835 − 1.015*(words/sentences) − 84.6*(syllables/words)
  const asl = totalWords / sentenceCount;
  const asw = syllables / totalWords;
  return 206.835 - 1.015 * asl - 84.6 * asw;
}

export function countModals(tokens: string[], modalVerbs: string[], modalPhrases: string[]): number {
  if (!tokens.length) return 0;
  const lower = tokens.map((t) => t.toLowerCase());
  const verbs = new Set(modalVerbs.map((v) => v.toLowerCase()));
  // Prepare phrase tokens (longest-first to avoid double counting)
  const phrases = modalPhrases
    .map((p) => p.toLowerCase().split(/\s+/))
    .sort((a, b) => b.length - a.length);

  let count = 0;
  let i = 0;
  while (i < lower.length) {
    let matched = false;
    // Try multi-word phrases first
    for (const ph of phrases) {
      let ok = true;
      for (let j = 0; j < ph.length; j++) {
        if (i + j >= lower.length || lower[i + j] !== ph[j]) { ok = false; break; }
      }
      if (ok) {
        count += 1;
        i += ph.length;
        matched = true;
        break;
      }
    }
    if (matched) continue;
    // Single-word modals
    if (verbs.has(lower[i])) count += 1;
    i += 1;
  }
  return count;
}

export function calcDisfluencyRatio(fillerCount: number, hedgeCount: number, totalWords: number): number {
  if (!totalWords) return 0;
  return (Math.max(0, fillerCount) + Math.max(0, hedgeCount)) / totalWords;
}


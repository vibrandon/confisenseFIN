export type SentimentCounts = {
  positive: number
  neutral: number
  negative: number
}

export function formatSentimentLines({ positive, neutral, negative }: SentimentCounts): string[] {
  const lines: string[] = []

  const pushLine = (count: number, label: string) => {
    if (count && Number.isFinite(count)) {
      const noun = count === 1 ? "sentence" : "sentences"
      lines.push(`${count} ${label} ${noun}`)
    }
  }

  pushLine(positive || 0, "positive")
  pushLine(neutral || 0, "neutral")
  pushLine(negative || 0, "negative")

  if (lines.length === 0) return ["No sentences detected."]
  return lines
}

export default formatSentimentLines


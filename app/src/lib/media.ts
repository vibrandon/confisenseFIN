const streams = new Set<MediaStream>();

export function registerStream(stream: MediaStream) {
  streams.add(stream);
}

export function unregisterStream(stream: MediaStream) {
  try {
    stream.getTracks().forEach((t) => t.stop());
  } catch {}
  streams.delete(stream);
}

export function stopAllStreams() {
  for (const s of streams) {
    try {
      s.getTracks().forEach((t) => t.stop());
    } catch {}
  }
  streams.clear();
}


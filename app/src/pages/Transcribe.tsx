import React, { useRef, useState } from "react";
import { transcribeVideo, TranscriptPayload } from "@/services/transcribe";

const TranscribePage: React.FC = () => {
  const [file, setFile] = useState<File | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<TranscriptPayload | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  const onChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    setError(null);
    setResult(null);
    const f = e.target.files?.[0] || null;
    setFile(f);
  };

  const onSubmit = async () => {
    if (!file) return;
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      const data = await transcribeVideo(file);
      setResult(data);
    } catch (e: any) {
      setError(e?.message || "Transcription failed.");
    } finally {
      setLoading(false);
    }
  };

  const downloadSrt = () => {
    if (!result) return;
    const blob = new Blob([result.srt], { type: "application/x-subrip;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = (file?.name?.replace(/\.[^.]+$/, "") || "transcript") + ".srt";
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="p-6 max-w-3xl mx-auto">
      <h1 className="text-2xl font-semibold mb-4">Transcribe a Video</h1>
      <div className="space-y-3 mb-4">
        <input
          ref={inputRef}
          type="file"
          accept="video/*"
          onChange={onChange}
          className="block"
        />
        <button
          onClick={onSubmit}
          disabled={!file || loading}
          className="px-4 py-2 rounded bg-blue-600 text-white disabled:opacity-50"
        >
          {loading ? "Transcribing..." : "Transcribe"}
        </button>
      </div>
      {error && <div className="text-red-600 text-sm mb-4">{error}</div>}
      {result && (
        <div className="space-y-4">
          <div>
            <h2 className="text-lg font-medium mb-2">Transcript</h2>
            <div className="p-3 rounded border bg-white whitespace-pre-wrap leading-relaxed">
              {result.text}
            </div>
          </div>
          {result.sentiment && (
            <div>
              <h2 className="text-lg font-medium mb-2">Sentiment</h2>
              {result.sentiment.overall && (
                <div className="mb-2 text-sm text-gray-700">
                  Overall: <span className="font-semibold">{result.sentiment.overall.label}</span>
                  {result.sentiment.overall.distribution && (
                    <span className="ml-2">
                      (pos {result.sentiment.overall.distribution["positive"] ?? 0} · neu {result.sentiment.overall.distribution["neutral"] ?? 0} · neg {result.sentiment.overall.distribution["negative"] ?? 0})
                    </span>
                  )}
                </div>
              )}
              <ul className="space-y-1 text-sm">
                {result.sentiment.sentences.slice(0, 12).map((s, i) => (
                  <li key={i} className="flex items-start gap-2">
                    <span
                      className={`px-2 py-0.5 rounded text-white capitalize ${
                        s.label.startsWith("pos")
                          ? "bg-green-600"
                          : s.label.startsWith("neg")
                          ? "bg-red-600"
                          : "bg-gray-500"
                      }`}
                    >
                      {s.label}
                    </span>
                    <span className="text-gray-800">{s.text}</span>
                  </li>
                ))}
              </ul>
            </div>
          )}
          <div>
            <button onClick={downloadSrt} className="px-3 py-2 rounded bg-green-600 text-white">
              Download SRT
            </button>
          </div>
        </div>
      )}
    </div>
  );
};

export default TranscribePage;

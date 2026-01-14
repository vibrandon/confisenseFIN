// Webcam recorder with live voice meter, face box, and gaze sampling.
import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import { useIsMobile } from "@/hooks/use-mobile";
import { GazeSample } from "@/types/analysis";
import { registerStream, stopAllStreams } from "@/lib/media";
import { RecorderSidePanel } from "@/components/analysis/RecorderSidePanel";

interface Props {
  onRecorded: (args: {
    videoBlob: Blob;
    audioBlob: Blob;
    gazeSamples: GazeSample[];
    faceVisibleRatio: number;
    avgVolume: number;
    durationMs: number;
    speakingRatio: number;
  }) => void;
  // Optional flag/message to prevent starting until a question is selected
  startDisabled?: boolean;
  startHint?: string;
}

type FaceDetectorType = {
  detect(video: HTMLVideoElement): Promise<{ boundingBox: DOMRectReadOnly }[]>;
};

export const RecorderPanel: React.FC<Props> = ({ onRecorded, startDisabled = false, startHint }) => {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const mediaStreamRef = useRef<MediaStream | null>(null);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const audioRecorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const audioChunksRef = useRef<Blob[]>([]);
  const analyserRef = useRef<AnalyserNode | null>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const rafRef = useRef<number | null>(null);
  const recordCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const recordRafRef = useRef<number | null>(null);
  const captureStreamRef = useRef<MediaStream | null>(null);
  const [recording, setRecording] = useState(false);
  const recordingRef = useRef(false);
  const [previewReady, setPreviewReady] = useState(false);
  const [volume, setVolume] = useState(0);
  const [gaze, setGaze] = useState<{ x: number; y: number } | null>(null);
  const [faceSupport, setFaceSupport] = useState<boolean>(false);
  const [showVolume, setShowVolume] = useState(true);
  const [showFace, setShowFace] = useState(true);
  const [showGaze, setShowGaze] = useState(true);
  const showVolumeRef = useRef(true);
  const showFaceRef = useRef(true);
  const showGazeRef = useRef(true);
  const gazeSamplesRef = useRef<GazeSample[]>([]);
  const framesWithFaceRef = useRef(0);
  const totalFramesRef = useRef(0);
  const startTimeRef = useRef<number>(0);
  const audioFrameCountRef = useRef(0);
  const audioSpeakingCountRef = useRef(0);
  const audioRmsSumRef = useRef(0);
  const SPEAKING_THRESHOLD = 0.035;

  // Offscreen canvas for lightweight eye-region processing
  const eyeCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const gazeRef = useRef<{ x: number; y: number } | null>(null);
  const nativeDetectorRef = useRef<FaceDetectorType | null>(null);

  const resumeAudio = useCallback(() => {
    try {
      if (audioCtxRef.current && audioCtxRef.current.state !== 'running') {
        void audioCtxRef.current.resume();
      }
    } catch {}
  }, []);

  const isMobile = useIsMobile();

  const setupStream = useCallback(async () => {
    setPreviewReady(false);
    const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'user', width: 1280, height: 720 }, audio: true });
    mediaStreamRef.current = stream;
    if (videoRef.current) {
      videoRef.current.srcObject = stream;
      await videoRef.current.play();
      setPreviewReady(true);
      try { if (audioCtxRef.current && audioCtxRef.current.state !== 'running') { void audioCtxRef.current.resume(); } } catch {}
    }

      const AudioCtx =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext: typeof AudioContext })
          .webkitAudioContext;
      const audioCtx = new AudioCtx();
    audioCtxRef.current = audioCtx;
    const source = audioCtx.createMediaStreamSource(stream);
    const analyser = audioCtx.createAnalyser();
    analyser.fftSize = 512;
    source.connect(analyser);
    analyserRef.current = analyser;

    // FaceDetector support only (no model downloads)
      const nativeSupported =
        typeof (window as unknown as { FaceDetector?: unknown }).FaceDetector !==
        'undefined';
      setFaceSupport(nativeSupported);
    registerStream(stream);
  }, []);

  const drawLoop = useCallback(async () => {
    const canvas = canvasRef.current;
    const video = videoRef.current;
    const analyser = analyserRef.current;
    if (!canvas || !video) {
      // Keep the loop alive until elements are ready
      rafRef.current = requestAnimationFrame(drawLoop);
      return;
    }

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    if (analyser) {
      const data = new Uint8Array(analyser.fftSize);
      analyser.getByteTimeDomainData(data);
      let sum = 0;
      for (let i = 0; i < data.length; i++) {
        const v = (data[i] - 128) / 128;
        sum += v * v;
      }
      const rms = Math.sqrt(sum / data.length);
      setVolume(rms);
      if (recordingRef.current) {
        audioFrameCountRef.current += 1;
        audioRmsSumRef.current += rms;
        if (rms > SPEAKING_THRESHOLD) audioSpeakingCountRef.current += 1;
      }
    }

    let box: { x: number; y: number; width: number; height: number } | null = null;
    if (
      typeof (window as unknown as { FaceDetector?: unknown }).FaceDetector !==
      'undefined'
    ) {
      try {
        if (!nativeDetectorRef.current) {
          nativeDetectorRef.current = new (
            window as unknown as {
              FaceDetector: new (opts: { fastMode: boolean }) => FaceDetectorType;
            }
          ).FaceDetector({ fastMode: true });
        }
        const faces = await nativeDetectorRef.current.detect(video);
        totalFramesRef.current += 1;
        if (faces && faces[0]) {
          framesWithFaceRef.current += 1;
          const f = faces[0].boundingBox as DOMRectReadOnly;
          box = { x: f.x, y: f.y, width: f.width, height: f.height };
        }
      } catch {}
    }

    if (box) {
      const styles = getComputedStyle(document.documentElement);
      // Heuristic gaze estimation from eye region (no extra models)
      let gazeX = box.x + box.width / 2;
      let gazeY = box.y + box.height / 2;
      try {
        const eyeCanvas = eyeCanvasRef.current || (eyeCanvasRef.current = document.createElement('canvas'));
        const eyeCtx = eyeCanvas.getContext('2d');
        if (eyeCtx && video.videoWidth && video.videoHeight) {
          const sampleW = 48, sampleH = 24;
          eyeCanvas.width = sampleW;
          eyeCanvas.height = sampleH;
          const sx = Math.max(0, Math.min(canvas.width, box.x + box.width * 0.15));
          const sy = Math.max(0, Math.min(canvas.height, box.y + box.height * 0.22));
          const sw = Math.max(1, Math.min(canvas.width - sx, box.width * 0.7));
          const sh = Math.max(1, Math.min(canvas.height - sy, box.height * 0.28));
          // Draw ROI into a tiny canvas for analysis
          eyeCtx.drawImage(video, sx, sy, sw, sh, 0, 0, sampleW, sampleH);
          const im = eyeCtx.getImageData(0, 0, sampleW, sampleH);
          const data = im.data;
          const hist = new Array<number>(256).fill(0);
          for (let i = 0; i < data.length; i += 4) {
            const lum = (0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2]) | 0;
            hist[lum]++;
          }
          const total = (data.length / 4) | 0;
          const cutoff = Math.max(5, Math.floor(total * 0.2));
          let acc = 0, thr = 40;
          for (let t = 0; t < 256; t++) { acc += hist[t]; if (acc >= cutoff) { thr = t; break; } }
          let cxSum = 0, cySum = 0, cnt = 0;
          let px = 0, py = 0;
          for (let i = 0; i < total; i++) {
            const off = i * 4;
            const lum = (0.299 * data[off] + 0.587 * data[off + 1] + 0.114 * data[off + 2]);
            if (lum <= thr) {
              cxSum += px; cySum += py; cnt++;
            }
            px++; if (px >= sampleW) { px = 0; py++; }
          }
          if (cnt > Math.max(8, Math.floor(total * 0.02))) {
            const eyeCx = cxSum / cnt;
            const eyeCy = cySum / cnt;
            gazeX = sx + (eyeCx / sampleW) * sw;
            gazeY = sy + (eyeCy / sampleH) * sh;
          }
        }
      } catch {}

      // Smooth and normalize
      const rawNx = canvas.width ? gazeX / canvas.width : 0.5;
      const rawNy = canvas.height ? gazeY / canvas.height : 0.5;
      const prev = gazeRef.current;
      const alpha = 0.25;
      const nx = prev ? prev.x * (1 - alpha) + rawNx * alpha : rawNx;
      const ny = prev ? prev.y * (1 - alpha) + rawNy * alpha : rawNy;
      const g = { x: nx, y: ny };
      gazeRef.current = g;
      setGaze(g);
      if (recordingRef.current) {
        gazeSamplesRef.current.push({ x: nx, y: ny, t: Date.now() });
      }

      // Draw gaze pointer if enabled
      if (showGazeRef.current) {
        ctx.beginPath();
        ctx.arc(gazeX, gazeY, 5.5, 0, Math.PI * 2);
        ctx.fillStyle = `hsl(${styles.getPropertyValue('--primary')})`;
        ctx.fill();
      }

      // Draw face overlay (subtle) only when face tool is visible
      if (showFaceRef.current) {
        // Subtle outline for the face area
        ctx.strokeStyle = `hsl(${styles.getPropertyValue('--primary-foreground')} / 0.22)`;
        ctx.lineWidth = 1.5;
        ctx.strokeRect(box.x, box.y, box.width, box.height);

        // Subtle face mesh (dot grid) within the detected box
        const meshColor = styles.getPropertyValue('--primary-foreground') || '0 0% 100%';
        const cols = 8;
        const rows = 6;
        const r = Math.max(1, Math.min(2, Math.min(box.width, box.height) / 120));
        ctx.fillStyle = `hsl(${meshColor} / 0.25)`;
        for (let i = 1; i < cols; i++) {
          const x = box.x + (i / cols) * box.width;
          for (let j = 1; j < rows; j++) {
            const y = box.y + (j / rows) * box.height;
            ctx.beginPath();
            ctx.arc(x, y, r, 0, Math.PI * 2);
            ctx.fill();
          }
        }
      }
    }

    rafRef.current = requestAnimationFrame(drawLoop);
  }, [faceSupport]);

  useEffect(() => {
    setupStream();
    rafRef.current = requestAnimationFrame(drawLoop);

    const gesture = () => {
      resumeAudio();
      window.removeEventListener('pointerdown', gesture);
      window.removeEventListener('keydown', gesture);
    };
    window.addEventListener('pointerdown', gesture, { once: true });
    window.addEventListener('keydown', gesture, { once: true });

    const handleVisibilityOrBlur = () => {
      if (document.visibilityState !== 'visible') {
        if (recordingRef.current) {
          try {
            const mr = mediaRecorderRef.current;
            const ar = audioRecorderRef.current;
            if (mr && mr.state !== 'inactive') {
              mr.ondataavailable = null;
              mr.onstop = null;
              mr.stop();
            }
            if (ar && ar.state !== 'inactive') {
              ar.ondataavailable = null;
              ar.onstop = null;
              ar.stop();
            }
          } catch {}
          chunksRef.current = [];
          audioChunksRef.current = [];
          setRecording(false);
          recordingRef.current = false;
          if (recordRafRef.current) {
            cancelAnimationFrame(recordRafRef.current);
            recordRafRef.current = null;
          }
          if (captureStreamRef.current) {
            try { captureStreamRef.current.getTracks().forEach((t) => t.stop()); } catch {}
            captureStreamRef.current = null;
          }
        }
        stopAllStreams();
        mediaStreamRef.current = null;
        if (videoRef.current) videoRef.current.srcObject = null;
        setPreviewReady(false);
      } else {
        if (!mediaStreamRef.current && !recordingRef.current) {
          setupStream();
        }
      }
    };

    document.addEventListener('visibilitychange', handleVisibilityOrBlur);
    window.addEventListener('blur', handleVisibilityOrBlur);
    window.addEventListener('pagehide', handleVisibilityOrBlur);
    window.addEventListener('focus', handleVisibilityOrBlur);
    window.addEventListener('force-stop-media', handleVisibilityOrBlur as EventListener);

    return () => {
      if (rafRef.current) cancelAnimationFrame(rafRef.current);
      if (recordRafRef.current) cancelAnimationFrame(recordRafRef.current);
      document.removeEventListener('visibilitychange', handleVisibilityOrBlur);
      window.removeEventListener('blur', handleVisibilityOrBlur);
      window.removeEventListener('pagehide', handleVisibilityOrBlur);
      window.removeEventListener('focus', handleVisibilityOrBlur);
      window.removeEventListener('force-stop-media', handleVisibilityOrBlur as EventListener);
      try {
        const mr = mediaRecorderRef.current;
        const ar = audioRecorderRef.current;
        if (mr && mr.state !== 'inactive') {
          mr.ondataavailable = null;
          mr.onstop = null;
          mr.stop();
        }
        if (ar && ar.state !== 'inactive') {
          ar.ondataavailable = null;
          ar.onstop = null;
          ar.stop();
        }
      } catch {}
      if (captureStreamRef.current) {
        try { captureStreamRef.current.getTracks().forEach((t) => t.stop()); } catch {}
        captureStreamRef.current = null;
      }
      // no external detector state
      stopAllStreams();
      mediaStreamRef.current = null;
      if (videoRef.current) videoRef.current.srcObject = null;
      if (audioCtxRef.current) {
        try { audioCtxRef.current.close(); } catch {}
        audioCtxRef.current = null;
      }
    };
  }, [setupStream, drawLoop]);

  

  const startRecording = useCallback(() => {
    // Guard: respect parent-provided requirement to select a question first
    if (startDisabled) return;
    const stream = mediaStreamRef.current;
    if (!stream) return;

    try { if (audioCtxRef.current && audioCtxRef.current.state !== 'running') { void audioCtxRef.current.resume(); } } catch {}

    // Mirror frames into an offscreen canvas and capture as a video track
    const videoEl = videoRef.current;
    if (!videoEl) return;
    const rc = document.createElement('canvas');
    rc.width = Math.max(1, videoEl.videoWidth || 1280);
    rc.height = Math.max(1, videoEl.videoHeight || 720);
    recordCanvasRef.current = rc;
    const rctx = rc.getContext('2d');
    if (!rctx) return;

    const draw = () => {
      const w = rc.width;
      const h = rc.height;
      rctx.save();
      rctx.setTransform(-1, 0, 0, 1, w, 0);
      rctx.drawImage(videoEl, 0, 0, w, h);
      rctx.restore();
      recordRafRef.current = requestAnimationFrame(draw);
    };
    draw();

    const canvasStream = rc.captureStream(30);
    captureStreamRef.current = canvasStream;
    const audioTrack = stream.getAudioTracks()[0];
    const combined = new MediaStream([
      canvasStream.getVideoTracks()[0],
      ...(audioTrack ? [audioTrack] : []),
    ]);

    const mr = new MediaRecorder(combined, { mimeType: 'video/webm;codecs=vp9,opus' });
    chunksRef.current = [];
    mr.ondataavailable = (e) => e.data.size && chunksRef.current.push(e.data);
    mr.start();
    mediaRecorderRef.current = mr;

    const audioStream = new MediaStream([audioTrack]);
    const ar = new MediaRecorder(audioStream, { mimeType: 'audio/webm;codecs=opus' });
    audioChunksRef.current = [];
    ar.ondataavailable = (e) => e.data.size && audioChunksRef.current.push(e.data);
    ar.start();
    audioRecorderRef.current = ar;

    gazeSamplesRef.current = [];
    framesWithFaceRef.current = 0;
    totalFramesRef.current = 0;
    startTimeRef.current = Date.now();
    audioFrameCountRef.current = 0;
    audioSpeakingCountRef.current = 0;
    audioRmsSumRef.current = 0;
    setRecording(true);
    recordingRef.current = true;
  }, [startDisabled]);

  const stopRecording = useCallback(() => {
    const mr = mediaRecorderRef.current;
    const ar = audioRecorderRef.current;
    if (!mr || !ar) return;

    const videoStop = new Promise<void>((resolve) => {
      mr.onstop = () => resolve();
    });
    const audioStop = new Promise<void>((resolve) => {
      ar.onstop = () => resolve();
    });

    mr.stop();
    ar.stop();
    if (recordRafRef.current) {
      cancelAnimationFrame(recordRafRef.current);
      recordRafRef.current = null;
    }
    if (captureStreamRef.current) {
      try { captureStreamRef.current.getTracks().forEach((t) => t.stop()); } catch {}
      captureStreamRef.current = null;
    }
    mediaStreamRef.current?.getTracks().forEach((t) => t.stop());
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setRecording(false);
    recordingRef.current = false;

    Promise.all([videoStop, audioStop]).then(() => {
      const videoBlob = new Blob(chunksRef.current, { type: 'video/webm' });
      const audioBlob = new Blob(audioChunksRef.current, { type: 'audio/webm' });
      const faceVisibleRatio = totalFramesRef.current > 0 ? framesWithFaceRef.current / totalFramesRef.current : 0;
      const durationMs = Date.now() - startTimeRef.current;
      const avgVolume = audioFrameCountRef.current > 0 ? (audioRmsSumRef.current / audioFrameCountRef.current) : volume;
      const speakingRatio = audioFrameCountRef.current > 0 ? (audioSpeakingCountRef.current / audioFrameCountRef.current) : 0;
      onRecorded({ videoBlob, audioBlob, gazeSamples: gazeSamplesRef.current, faceVisibleRatio, avgVolume, durationMs, speakingRatio });
    });
  }, [onRecorded, volume]);

  // Cancel current recording attempt without saving any blobs
  const cancelRecording = useCallback(() => {
    try {
      const mr = mediaRecorderRef.current;
      const ar = audioRecorderRef.current;
      if (mr) {
        mr.ondataavailable = null;
        mr.onstop = null;
        if (mr.state !== 'inactive') mr.stop();
      }
      if (ar) {
        ar.ondataavailable = null;
        ar.onstop = null;
        if (ar.state !== 'inactive') ar.stop();
      }
    } catch {}
    if (recordRafRef.current) {
      cancelAnimationFrame(recordRafRef.current);
      recordRafRef.current = null;
    }
    if (captureStreamRef.current) {
      try { captureStreamRef.current.getTracks().forEach((t) => t.stop()); } catch {}
      captureStreamRef.current = null;
    }
    // Clear collected data and reset state; keep preview stream alive
    chunksRef.current = [];
    audioChunksRef.current = [];
    gazeSamplesRef.current = [];
    framesWithFaceRef.current = 0;
    totalFramesRef.current = 0;
    audioFrameCountRef.current = 0;
    audioSpeakingCountRef.current = 0;
    audioRmsSumRef.current = 0;
    setRecording(false);
    recordingRef.current = false;
  }, []);

  const toggleVolume = useCallback(() => {
    resumeAudio();
    setShowVolume((v) => {
      const nv = !v;
      showVolumeRef.current = nv;
      return nv;
    });
  }, [resumeAudio]);

  const toggleFace = useCallback(() => {
    resumeAudio();
    setShowFace((v) => {
      const nv = !v;
      showFaceRef.current = nv;
      return nv;
    });
  }, [resumeAudio]);

  const toggleGaze = useCallback(() => {
    resumeAudio();
    setShowGaze((v) => {
      const nv = !v;
      showGazeRef.current = nv;
      return nv;
    });
  }, [resumeAudio]);

  const volumePct = useMemo(() => Math.min(100, Math.round(volume * 100 * 2)), [volume]);
  const gazeText = gaze ? `${Math.round((1 - Math.abs(gaze.x - 0.5) * 2) * 100)}% center` : '—';

  return (
    <>
      <section className="rounded-xl border bg-card p-4 shadow-soft w-full max-w-[672px]">
        <div className="mb-3 text-center">
          <h2 className="text-lg font-semibold">Record your answer</h2>
          <p className="text-xs text-muted-foreground">1-minute response. {isMobile ? 'Tip: Use landscape for better framing.' : 'Tip: Keep the camera at eye height.'}</p>
        </div>

        <div className="flex flex-col items-center">
          <div
            className="relative w-[640px] h-[360px] rounded-lg overflow-hidden bg-background"
            style={{ transform: "scaleX(-1)" }}
          >
            <video ref={videoRef} className="w-full h-full" playsInline muted />
            <canvas ref={canvasRef} className="absolute inset-0 w-full h-full pointer-events-none"/>
          </div>
          <div className="flex flex-col items-center justify-center mt-4 w-full gap-2">
            {recording ? (
              <>
                <Button variant="destructive" onClick={stopRecording} aria-label="Stop recording">Stop</Button>
                <Button variant="secondary" onClick={cancelRecording} aria-label="Cancel recording">Cancel</Button>
              </>
            ) : (
              <Button onClick={startRecording} aria-label="Start recording" disabled={!previewReady || startDisabled}>Start</Button>
            )}
            {!recording && (startDisabled || !previewReady) && (
              <div className="text-[11px] text-muted-foreground italic">
                {!previewReady ? 'Allow camera and microphone to start.' : (startHint || 'Select a question to enable recording.')}
              </div>
            )}
          </div>
        </div>
      </section>

      <section className={`rounded-xl border bg-card p-4 shadow-soft w-full max-w-[560px] mx-auto`}>
            <div className="text-xs text-muted-foreground italic text-center max-w-[672px]">
              Experimental: Face detection and gaze direction may not work in all browsers.
              For best results, use a recent Chromium-based browser on desktop.
            </div>
        <RecorderSidePanel className="py-3"
          volumePct={volumePct}
          faceSupport={faceSupport}
          gazeText={gazeText}
          showVolume={showVolume}
          showFace={showFace}
          showGaze={showGaze}
          onToggleVolume={toggleVolume}
          onToggleFace={toggleFace}
          onToggleGaze={toggleGaze}
          disabled={recording}
        />
      </section>
    </>
  );
};

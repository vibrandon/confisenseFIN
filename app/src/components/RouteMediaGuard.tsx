import { useEffect } from 'react';
import { useLocation } from 'react-router-dom';
import { stopAllStreams } from '@/lib/media';

// Route-level safety: when leaving the record page, ensure all media streams
// (global and element-attached) are stopped to release camera/mic promptly.
function stopAllElementStreams() {
  const nodes = Array.from(document.querySelectorAll('video, audio')) as Array<
    HTMLVideoElement | HTMLAudioElement
  >;
  for (const el of nodes) {
    const anyEl = el as unknown as { srcObject?: unknown };
    const stream = anyEl.srcObject as MediaStream | undefined;
    if (stream && typeof (stream as MediaStream).getTracks === 'function') {
      try {
        (stream as MediaStream).getTracks().forEach((t) => t.stop());
      } catch {}
      anyEl.srcObject = undefined;
    }
  }
}

export default function RouteMediaGuard() {
  const { pathname } = useLocation();

  useEffect(() => {
    if (pathname !== '/record') {
      window.dispatchEvent(new Event('force-stop-media'));
      stopAllStreams();
      setTimeout(() => stopAllElementStreams(), 0);
    }
  }, [pathname]);

  return null;
}

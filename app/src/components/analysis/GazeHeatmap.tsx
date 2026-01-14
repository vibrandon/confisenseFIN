import React, { useEffect, useMemo, useRef } from 'react';

export type GazeHeatmapPoint = { x: number; y: number; w?: number };

export type GazeHeatmapProps = {
  grid_w?: number;
  grid_h?: number;
  counts?: number[];
  points?: GazeHeatmapPoint[]; // normalised [0,1] coords
  mean_xy?: [number, number] | null;
  // Deprecated: canvas CSS size now auto-sizes responsively
  width?: number;
  height?: number;
  debug?: boolean;
  emptyReason?: string;
  maxHeight?: number; // default 360px
};

const MAX_W_FROM_MAX_H_16_9 = (maxH: number) => (maxH * 16) / 9;

function norm01(v: number) { return Math.max(0, Math.min(1, v)); }

export const GazeHeatmap: React.FC<GazeHeatmapProps> = ({
  grid_w,
  grid_h,
  counts,
  points,
  mean_xy,
  width: _deprecatedWidth,
  height: _deprecatedHeight,
  debug = false,
  emptyReason,
  maxHeight = 360,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  // Derive points from grid if no explicit points provided
  const heatPoints = useMemo<GazeHeatmapPoint[]>(() => {
    if (Array.isArray(points) && points.length) return points;
    const gw = typeof grid_w === 'number' ? Math.max(1, grid_w) : 0;
    const gh = typeof grid_h === 'number' ? Math.max(1, grid_h) : 0;
    if (!gw || !gh || !Array.isArray(counts) || !counts.length) return [];
    const out: GazeHeatmapPoint[] = [];
    for (let j = 0; j < gh; j++) {
      for (let i = 0; i < gw; i++) {
        const idx = j * gw + i;
        const v = norm01(Number(counts[idx] ?? 0));
        if (v <= 0) continue;
        out.push({ x: (i + 0.5) / gw, y: (j + 0.5) / gh, w: v });
      }
    }
    return out;
  }, [points, grid_w, grid_h, counts]);

  useEffect(() => {
    const container = containerRef.current;
    const canvas = canvasRef.current;
    if (!container || !canvas) return;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const resizeAndDraw = () => {
      const isDark = document.documentElement.classList.contains('dark');
      const parentW = container.clientWidth || 0;
      const maxW = Math.min(parentW, MAX_W_FROM_MAX_H_16_9(maxHeight));
      const cssW = Math.max(1, Math.floor(maxW));
      const cssH = Math.max(1, Math.floor((cssW * 9) / 16));
      const dpr = Math.max(1, Math.min(3, window.devicePixelRatio || 1));

      // Size the canvas buffer to device pixels, but keep CSS size fluid
      canvas.style.width = `${cssW}px`;
      canvas.style.height = `${cssH}px`;
      const pxW = Math.floor(cssW * dpr);
      const pxH = Math.floor(cssH * dpr);
      if (canvas.width !== pxW) canvas.width = pxW;
      if (canvas.height !== pxH) canvas.height = pxH;

      // Reset transform to map CSS pixels to device pixels
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      // Clear
      ctx.clearRect(0, 0, cssW, cssH);

      // Background subtle fill to blend with card
      ctx.fillStyle = isDark ? 'rgba(255,255,255,0.02)' : 'rgba(0,0,0,0.02)';
      ctx.fillRect(0, 0, cssW, cssH);

      // Draw heat via radial gradients
      const allZero = heatPoints.length === 0;
      if (!allZero) {
        const radiusBase = Math.max(8, Math.min(cssW, cssH) * 0.12);
        const prevOp = ctx.globalCompositeOperation;
        ctx.globalCompositeOperation = 'lighter';
        for (const p of heatPoints) {
          const w = typeof p.w === 'number' ? norm01(p.w) : 1;
          const cx = norm01(p.x) * cssW;
          const cy = norm01(p.y) * cssH;
          const r = radiusBase;
          const g = ctx.createRadialGradient(cx, cy, 0, cx, cy, r);
          const alphaScale = isDark ? 0.55 : 0.45;
          g.addColorStop(0.0, `rgba(255,0,0,${(0.35 * w) * alphaScale})`);
          g.addColorStop(0.4, `rgba(255,165,0,${(0.25 * w) * alphaScale})`);
          g.addColorStop(1.0, 'rgba(255,165,0,0)');
          ctx.fillStyle = g;
          ctx.beginPath();
          ctx.arc(cx, cy, r, 0, Math.PI * 2);
          ctx.fill();
        }
        ctx.globalCompositeOperation = prevOp;
      }

      // Optional grid outline in debug mode (if grid present)
      if (debug && grid_w && grid_h) {
        const cw = cssW / Math.max(1, grid_w);
        const ch = cssH / Math.max(1, grid_h);
        ctx.strokeStyle = isDark ? 'rgba(255,255,255,0.2)' : 'rgba(0,0,0,0.15)';
        ctx.lineWidth = 1;
        for (let i = 0; i <= grid_w; i++) {
          const x = Math.floor(i * cw) + 0.5;
          ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, cssH); ctx.stroke();
        }
        for (let j = 0; j <= grid_h; j++) {
          const y = Math.floor(j * ch) + 0.5;
          ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(cssW, y); ctx.stroke();
        }
      }

      // Soft vignette to emphasise centre
      const vignette = ctx.createRadialGradient(
        cssW / 2, cssH / 2, Math.min(cssW, cssH) * 0.15,
        cssW / 2, cssH / 2, Math.max(cssW, cssH) * 0.7
      );
      vignette.addColorStop(0, 'rgba(0,0,0,0)');
      vignette.addColorStop(1, isDark ? 'rgba(0,0,0,0.22)' : 'rgba(0,0,0,0.10)');
      ctx.fillStyle = vignette;
      ctx.fillRect(0, 0, cssW, cssH);

      // Centre dashed hitbox (indicates "centred gaze")
      const hitR = Math.max(8, Math.min(cssW, cssH) * 0.18);
      ctx.save();
      ctx.setLineDash([6, 6]);
      ctx.lineWidth = 1.5;
      ctx.strokeStyle = isDark ? 'rgba(255,255,255,0.6)' : 'rgba(0,0,0,0.5)';
      ctx.beginPath();
      ctx.arc(cssW / 2, cssH / 2, hitR, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();

      // Centre dot
      ctx.beginPath();
      ctx.arc(cssW / 2, cssH / 2, Math.max(2, Math.floor(Math.min(cssW, cssH) * 0.01)), 0, Math.PI * 2);
      ctx.fillStyle = isDark ? 'rgba(255,255,255,0.6)' : 'rgba(0,0,0,0.35)';
      ctx.fill();

      // Optional mean marker
      if (mean_xy && mean_xy.length === 2) {
        const mx = norm01(mean_xy[0]);
        const my = norm01(mean_xy[1]);
        const px = mx * cssW;
        const py = my * cssH;
        const r = Math.max(3, Math.floor(Math.min(cssW, cssH) * 0.012));
        ctx.beginPath();
        ctx.arc(px, py, r + 2, 0, Math.PI * 2);
        ctx.fillStyle = isDark ? 'rgba(0,0,0,0.35)' : 'rgba(0,0,0,0.25)';
        ctx.fill();
        ctx.beginPath();
        ctx.arc(px, py, r, 0, Math.PI * 2);
        ctx.fillStyle = 'rgba(255,255,255,0.85)';
        ctx.fill();
      }

      // Overlay when there is no signal
      if (heatPoints.length === 0) {
        ctx.fillStyle = isDark ? 'rgba(0,0,0,0.35)' : 'rgba(255,255,255,0.85)';
        ctx.fillRect(0, 0, cssW, cssH);
        ctx.fillStyle = isDark ? 'rgba(255,255,255,0.8)' : 'rgba(0,0,0,0.7)';
        ctx.font = `${Math.max(12, Math.floor(cssH * 0.04))}px system-ui, -apple-system, Segoe UI, Roboto, sans-serif`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText('No gaze signal', cssW / 2, cssH / 2 - Math.max(6, cssH * 0.02));
        if (emptyReason) {
          ctx.fillStyle = isDark ? 'rgba(255,255,255,0.7)' : 'rgba(0,0,0,0.55)';
          ctx.font = `${Math.max(10, Math.floor(cssH * 0.035))}px system-ui, -apple-system, Segoe UI, Roboto, sans-serif`;
          ctx.fillText(String(emptyReason), cssW / 2, cssH / 2 + Math.max(10, cssH * 0.03));
        }
      }
    };

    // Initial draw and observer for responsiveness
    resizeAndDraw();
    const ro = new ResizeObserver(() => resizeAndDraw());
    ro.observe(container);
    window.addEventListener('orientationchange', resizeAndDraw);
    window.addEventListener('resize', resizeAndDraw);
    return () => {
      try { ro.disconnect(); } catch {}
      window.removeEventListener('orientationchange', resizeAndDraw);
      window.removeEventListener('resize', resizeAndDraw);
    };
  }, [grid_w, grid_h, counts, heatPoints, mean_xy, debug, emptyReason, maxHeight]);

  return (
    <div className="flex flex-col items-center gap-2 w-full">
      <div
        ref={containerRef}
        className="relative w-full max-w-[640px] mx-auto rounded-md border border-border bg-muted/10 dark:bg-muted/5 overflow-hidden"
        style={{ maxHeight, aspectRatio: '16 / 9' }}
      >
        <canvas ref={canvasRef} />
      </div>
      <div className="text-xs text-muted-foreground">Hotter colours = looked at more</div>
    </div>
  );
};

export default GazeHeatmap;

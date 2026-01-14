import React from "react";
import clsx from "clsx";
import { Button } from "@/components/ui/button";

type Props = {
  volumePct: number;
  faceSupport: boolean;
  gazeText: string;
  showVolume: boolean;
  showFace: boolean;
  showGaze: boolean;
  onToggleVolume: () => void;
  onToggleFace: () => void;
  onToggleGaze: () => void;
  disabled?: boolean;
  className?: string;
};

// Side panel for live voice/face/gaze status with quick toggles.
export const RecorderSidePanel: React.FC<Props> = ({
  volumePct,
  faceSupport,
  gazeText,
  showVolume,
  showFace,
  showGaze,
  onToggleVolume,
  onToggleFace,
  onToggleGaze,
  disabled,
  className,
}) => {
  return (
    <aside className={clsx("w-full", className)}>
      <div className="grid gap-3">
        {showVolume && (
          <div className="rounded-md border bg-background/70 backdrop-blur p-3">
            <div className="text-xs text-muted-foreground">Voice level</div>
            <div className="h-2 rounded bg-muted overflow-hidden">
              <div className="h-full bg-accent transition-smooth" style={{ width: `${volumePct}%` }} />
            </div>
          </div>
        )}

        {showFace && (
          <div className="rounded-md border bg-background/70 backdrop-blur p-3">
            <div className="text-xs text-muted-foreground">Face detection</div>
            <div className="text-sm">{faceSupport ? "Active" : "Unavailable in this browser"}</div>
          </div>
        )}

        {showGaze && (
          <div className="rounded-md border bg-background/70 backdrop-blur p-3">
            <div className="text-xs text-muted-foreground">Gaze direction</div>
            <div className="text-sm">{gazeText}</div>
          </div>
        )}
      </div>

      <div className="flex justify-center gap-2 mt-4">
        <Button
          variant={showVolume ? "default" : "secondary"}
          onClick={onToggleVolume}
          aria-label="Toggle voice level"
          disabled={disabled}
        >
          Voice
        </Button>
        <Button
          variant={showFace ? "default" : "secondary"}
          onClick={onToggleFace}
          aria-label="Toggle face detection"
          disabled={disabled}
        >
          Face
        </Button>
        <Button
          variant={showGaze ? "default" : "secondary"}
          onClick={onToggleGaze}
          aria-label="Toggle gaze direction"
          disabled={disabled}
        >
          Gaze
        </Button>
      </div>
    </aside>
  );
};

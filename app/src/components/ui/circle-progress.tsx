import React from "react";

type Props = {
  value: number; // 0..1
  size?: number; // px
  thickness?: number; // px
  color?: string; // progress color
  bgColor?: string; // track color
  label?: string;
  className?: string;
};

export function CircleProgress({
  value,
  size = 88,
  thickness = 10,
  color = "hsl(var(--primary))",
  bgColor = "hsl(var(--muted))",
  label,
  className,
}: Props) {
  const pct = Math.max(0, Math.min(1, value));
  const radius = (size - thickness) / 2;
  const cx = size / 2;
  const cy = size / 2;
  const circumference = 2 * Math.PI * radius;
  const dash = circumference * pct;
  const gap = circumference - dash;
  const percentText = Math.round(pct * 100);

  return (
    <div
      className={className}
      aria-label={label ?? "progress"}
      role="img"
      style={{ width: size, height: size, display: "inline-block" }}
    >
      <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`}>
        {/* Track */}
        <circle
          cx={cx}
          cy={cy}
          r={radius}
          fill="none"
          stroke={bgColor}
          strokeWidth={thickness}
          strokeLinecap="round"
        />
        {/* Progress */}
        <circle
          cx={cx}
          cy={cy}
          r={radius}
          fill="none"
          stroke={color}
          strokeWidth={thickness}
          strokeLinecap="round"
          strokeDasharray={`${dash} ${gap}`}
          transform={`rotate(-90 ${cx} ${cy})`}
        />
        {/* Label */}
        <text
          x={cx}
          y={cy + Math.max(6, Math.round(size * 0.04))}
          textAnchor="middle"
          fontSize={Math.max(12, Math.round(size * 0.26))}
          fontWeight={700}
          fill="hsl(var(--foreground))"
        >
          {percentText}
        </text>
      </svg>
    </div>
  );
}

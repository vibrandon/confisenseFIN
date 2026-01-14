import * as React from "react";
import { Info } from "lucide-react";
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from "@/components/ui/tooltip";

export type MetricTileProps = {
  title: string;
  value: string | number;
  subtitle?: string;
  info?: string;
  footnote?: string;
  testId?: string;
  className?: string;
};

export function MetricTile({
  title,
  value,
  subtitle,
  info,
  footnote,
  testId,
  className,
}: MetricTileProps) {
  return (
    <div
      className={[
        "rounded-2xl border bg-card text-card-foreground shadow-sm",
        "p-3 md:p-4",
        className ?? "",
      ].join(" ")}
      data-testid={testId}
      role="group"
    >
      <div className="flex items-center justify-between gap-2">
        <div className="text-xs font-medium leading-none text-foreground/90">{title}</div>
        {info ? (
          <TooltipProvider delayDuration={100}>
            <Tooltip>
              <TooltipTrigger asChild>
                <button
                  type="button"
                  aria-label={`${title} info`}
                  className="shrink-0 inline-flex h-6 w-6 items-center justify-center rounded-full p-1 text-muted-foreground hover:bg-muted focus:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                >
                  <Info className="h-3.5 w-3.5" aria-hidden="true" />
                </button>
              </TooltipTrigger>
              <TooltipContent className="max-w-xs text-xs leading-5">{info}</TooltipContent>
            </Tooltip>
          </TooltipProvider>
        ) : null}
      </div>

      <div className="mt-0.5 text-2xl font-semibold tabular-nums leading-tight">{value}</div>
      {subtitle ? (
        <div className="mt-0.5 text-xs text-muted-foreground">{subtitle}</div>
      ) : null}

      {footnote ? (
        <div className="mt-2 text-[11px] text-muted-foreground">{footnote}</div>
      ) : null}
    </div>
  );
}

export default MetricTile;

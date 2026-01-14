import * as React from "react";
import { cn } from "@/lib/utils";

export interface BadgeProps extends React.HTMLAttributes<HTMLSpanElement> {
  variant?: "default" | "secondary" | "outline";
}

export const Badge = React.forwardRef<HTMLSpanElement, BadgeProps>(
  ({ className, variant = "secondary", ...props }, ref) => {
    const base = "inline-flex items-center rounded px-2 py-0.5 text-[11px]";
    const variants: Record<NonNullable<BadgeProps["variant"]>, string> = {
      default: "bg-primary text-primary-foreground",
      secondary: "bg-muted/40 text-muted-foreground border",
      outline: "border text-foreground",
    };
    return (
      <span ref={ref} className={cn(base, variants[variant], className)} {...props} />
    );
  }
);
Badge.displayName = "Badge";


import * as React from "react";
import { cn } from "@/lib/utils";

// Lightweight ScrollArea fallback using a div with overflow.
// Matches shadcn/ui API surface (export name + className usage).

export interface ScrollAreaProps extends React.HTMLAttributes<HTMLDivElement> {}

export const ScrollArea = React.forwardRef<HTMLDivElement, ScrollAreaProps>(
  ({ className, style, ...props }, ref) => {
    return (
      <div
        ref={ref}
        className={cn("relative overflow-auto", className)}
        style={style}
        {...props}
      />
    );
  }
);
ScrollArea.displayName = "ScrollArea";


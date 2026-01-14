import * as React from "react";
import { cn } from "@/lib/utils";

// Lightweight, accessible accordion using native <details>/<summary>
// API-compatible names with shadcn/ui: Accordion, AccordionItem, AccordionTrigger, AccordionContent.

type AccordionContextValue = {
  type: "single" | "multiple";
};

const AccordionContext = React.createContext<AccordionContextValue | null>(null);

type AccordionProps = React.HTMLAttributes<HTMLDivElement> & {
  type?: "single" | "multiple";
};

export const Accordion: React.FC<AccordionProps> = ({ type = "multiple", className, ...props }) => {
  return (
    <AccordionContext.Provider value={{ type }}>
      <div className={cn("w-full", className)} {...props} />
    </AccordionContext.Provider>
  );
};

type AccordionItemProps = React.HTMLAttributes<HTMLDivElement> & {
  value: string;
  defaultOpen?: boolean;
  onOpenChange?: (open: boolean) => void;
  children: React.ReactNode;
};

type TriggerElement = React.ReactElement<any> & { type: { displayName?: string } };
type ContentElement = React.ReactElement<any> & { type: { displayName?: string } };

export const AccordionItem: React.FC<AccordionItemProps> = ({ value: _value, defaultOpen, onOpenChange, className, children }) => {
  const [open, setOpen] = React.useState<boolean>(!!defaultOpen);

  // Extract Trigger and Content children by component type
  const kids = React.Children.toArray(children) as React.ReactNode[];
  let triggerEl: TriggerElement | null = null;
  let contentEl: ContentElement | null = null;
  kids.forEach((child: any) => {
    if (!React.isValidElement(child)) return;
    const name = (child.type as any)?.displayName;
    if (name === "AccordionTrigger") triggerEl = child as TriggerElement;
    if (name === "AccordionContent") contentEl = child as ContentElement;
  });

  const onToggle = (e: React.SyntheticEvent<HTMLDetailsElement>) => {
    const next = (e.currentTarget as HTMLDetailsElement).open;
    setOpen(next);
    onOpenChange?.(next);
  };

  return (
    <details className={cn("group rounded-xl", className)} open={open} onToggle={onToggle}>
      <summary
        className={cn(
          "flex cursor-pointer list-none items-center justify-between rounded-xl px-3 py-2 text-sm font-medium outline-none hover:bg-muted/40",
          "focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 focus-visible:ring-offset-background"
        )}
        aria-expanded={open}
      >
        <div className="flex-1">{triggerEl ? triggerEl.props.children : null}</div>
        <svg
          className={cn("ml-2 h-4 w-4 transition-transform", open ? "rotate-180" : "rotate-0")}
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          strokeWidth="2"
          strokeLinecap="round"
          strokeLinejoin="round"
          aria-hidden
        >
          <polyline points="6 9 12 15 18 9" />
        </svg>
      </summary>
      <div className={cn("px-3 pb-3 pt-2")}>{contentEl ? contentEl.props.children : null}</div>
    </details>
  );
};

type TriggerProps = React.HTMLAttributes<HTMLDivElement> & { children: React.ReactNode };
export const AccordionTrigger: React.FC<TriggerProps> = ({ children }) => {
  // Marker component; rendering handled by AccordionItem
  return <>{children}</>;
};
AccordionTrigger.displayName = "AccordionTrigger";

type ContentProps = React.HTMLAttributes<HTMLDivElement> & { children: React.ReactNode };
export const AccordionContent: React.FC<ContentProps> = ({ children }) => {
  // Marker component; rendering handled by AccordionItem
  return <>{children}</>;
};
AccordionContent.displayName = "AccordionContent";


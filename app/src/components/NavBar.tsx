// Top navigation: branding, primary tabs, and theme toggle (no auth).
import { Link, useLocation, useNavigate } from "react-router-dom";
import { Moon, Sun } from "lucide-react";
import { useTheme } from "@/hooks/use-theme";

export default function NavBar() {
  const navigate = useNavigate();
  const { pathname } = useLocation();
  const { theme, toggleTheme } = useTheme();

  const Tab = ({ to, label }: { to: string; label: string }) => (
    <Link
      to={to}
      className={
        "px-3 py-1 rounded hover:bg-accent" + (pathname === to ? " font-semibold" : "")
      }
    >
      {label}
    </Link>
  );

  return (
    <nav className="border-b border-border bg-background/80 backdrop-blur px-4 py-3 flex items-center justify-between">
      <div className="flex items-center gap-4">
        <button
          className="font-heading text-lg font-semibold text-primary hover:text-primary/80"
          onClick={() => navigate("/")}
        >
          ConfiSense
        </button>
        <Tab to="/record" label="Record" />
        <Tab to="/upload" label="Upload" />
        <Tab to="/about" label="About" />
      </div>
      <div className="flex items-center gap-3">
        <button
          type="button"
          onClick={toggleTheme}
          aria-label="Toggle dark mode"
          className="inline-flex h-8 w-8 items-center justify-center rounded hover:bg-accent text-muted-foreground"
          title={theme === "dark" ? "Switch to light mode" : "Switch to dark mode"}
        >
          {theme === "dark" ? (
            <Sun className="h-4 w-4" />
          ) : (
            <Moon className="h-4 w-4" />
          )}
        </button>
        {/* No auth or account UI in stateless mode */}
      </div>
    </nav>
  );
}

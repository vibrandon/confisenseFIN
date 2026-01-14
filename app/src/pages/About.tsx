
// Static About page: explains features and tech stack.
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Atom, Server, ScanFace, Layers, Zap, type LucideIcon } from "lucide-react";

const About = () => (
  <div className="min-h-screen bg-gradient-surface text-foreground flex flex-col">
    <main className="flex-1 flex flex-col justify-start items-stretch w-full max-w-7xl mx-auto p-6 md:p-8 space-y-6">
      <header className="text-center space-y-3">
        <h1 className="text-4xl font-bold">About ConfiSense</h1>
        <p className="text-muted-foreground">
          ConfiSense helps you practice interview responses with real-time recording and
          AI-powered analysis across audio, text, and visual cues. Track progress and build
          confidence over time.
        </p>
      </header>

      <Card>
        <CardHeader>
          <CardTitle>How Confidence Scores Are Calculated</CardTitle>
        </CardHeader>
        <CardContent className="space-y-4 text-sm text-muted-foreground">
          <ul className="list-disc pl-5 space-y-1">
            <li>
              <span className="font-medium text-foreground">Audio:</span> steadiness of volume and natural pacing (fewer long pauses).
            </li>
            <li>
              <span className="font-medium text-foreground">Visual:</span> consistent eye contact, head steadiness, and face presence.
            </li>
            <li>
              <span className="font-medium text-foreground">Text:</span> clarity of wording, fewer fillers, and overall tone.
            </li>
            <li>
              <span className="font-medium text-foreground">Overall:</span> a weighted blend of audio, visual, and text.
            </li>
          </ul>
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>Tech Stack</CardTitle>
        </CardHeader>
        <CardContent>
          <div className="grid gap-8 sm:grid-cols-2 lg:grid-cols-3">
            {([
              {
                icon: Atom,
                color: "text-sky-500",
                title: "React.js",
                bullets: [
                  "Component-driven UI",
                  "SPA routing with React router",
                  "Hooks for state and effects",
                ],
              },
              {
                icon: Server,
                color: "text-indigo-500",
                title: "Flask API",
                bullets: [
                  "Lightweight Python service",
                  "Bridges ML + analysis",
                  "CORS-enabled endpoints",
                ],
              },
              {
                icon: ScanFace,
                color: "text-pink-500",
                title: "OpenCV",
                bullets: [
                  "Video frame heuristics",
                  "Feature extraction",
                  "Image processing utils",
                ],
              },
              {
                icon: Layers,
                color: "text-purple-500",
                title: "Tailwind CSS",
                bullets: [
                  "Responsive design system",
                  "Radix primitives",
                  "Accessible components",
                ],
              },
              {
                icon: Zap,
                color: "text-violet-500",
                title: "Vite",
                bullets: [
                  "Fast dev server + HMR",
                  "TypeScript & React friendly",
                  "Optimized builds via Rollup",
                ],
              },
            ] as Array<{ icon: LucideIcon; color: string; title: string; bullets: string[] }>).map(
              ({ icon: Icon, color, title, bullets }) => (
                <div key={title} className="flex flex-col items-center text-center gap-3">
                  <div className="w-16 h-16 rounded-full bg-secondary/40 flex items-center justify-center shadow-sm">
                    <Icon className={`w-10 h-10 ${color}`} />
                  </div>
                  <h3 className="font-semibold">{title}</h3>
                  <ul className="list-disc text-left pl-5 space-y-1 text-sm text-muted-foreground">
                    {bullets.map((b) => (
                      <li key={b}>{b}</li>
                    ))}
                  </ul>
                </div>
              ),
            )}
          </div>
        </CardContent>
      </Card>
    </main>
  </div>
);

export default About;

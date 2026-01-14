// App root: wires providers and routes for the SPA.
import { Toaster } from "@/components/ui/toaster";
import { Toaster as Sonner } from "@/components/ui/sonner";
import { TooltipProvider } from "@/components/ui/tooltip";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { BrowserRouter, Routes, Route } from "react-router-dom";
import Home from "./pages/Index";
import Analyze from "./pages/Analyze";
import Record from "./pages/Record";
import Upload from "./pages/Upload";
import NotFound from "./pages/NotFound";
import About from "./pages/About";
import Results from "./pages/Results";
import Transcribe from "./pages/Transcribe";
import NavBar from "@/components/NavBar";
import RouteMediaGuard from "@/components/RouteMediaGuard";

const queryClient = new QueryClient();

const App = () => (
  <QueryClientProvider client={queryClient}>
    <TooltipProvider>
      <Toaster />
      <Sonner />
      <BrowserRouter>
        <RouteMediaGuard />
        <NavBar />
        <Routes>
          <Route path="/" element={<Home />} />
          <Route path="/analyze" element={<Analyze />} />
          <Route path="/record" element={<Record />} />
          <Route path="/results" element={<Results />} />
          <Route path="/upload" element={<Upload />} />
          <Route path="/transcribe" element={<Transcribe />} />
          <Route path="/about" element={<About />} />
          <Route path="*" element={<NotFound />} />
        </Routes>
      </BrowserRouter>
    </TooltipProvider>
  </QueryClientProvider>
);

export default App;

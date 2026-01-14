// Simple category-based random question generator for practice prompts.
import React, { useMemo } from "react";
import { Button } from "@/components/ui/button";
import { Select, SelectTrigger, SelectContent, SelectItem, SelectValue } from "@/components/ui/select";

type Props = {
  question: string;
  category: string;
  onChange: (next: { question: string; category: string }) => void;
  // When false, hide category selector and Generate button, showing only the question.
  showControls?: boolean;
};

const QUESTIONS: Record<string, string[]> = {
  General: [
    "Tell me about yourself.",
    "Why do you want this role?",
    "What are your strengths and weaknesses?",
    "Describe your proudest professional achievement.",
    "Where do you see yourself in five years?",
  ],
  Behavioral: [
    "Tell me about a time you overcame a challenge.",
    "Describe a situation where you showed leadership.",
    "Give an example of a time you dealt with conflict at work.",
    "Tell me about a mistake you made and what you learned.",
    "Describe a time you had to prioritize under pressure.",
  ],
  Technical: [
    "Explain a complex technical concept to a non-technical audience.",
    "Walk me through a recent project and your role.",
    "How do you approach debugging a difficult issue?",
    "What trade-offs did you consider in a design decision?",
    "Describe how you ensure code quality and reliability.",
  ],
  Leadership: [
    "How do you motivate a team through change?",
    "Describe your management style.",
    "Tell me about a time you developed someone's skills.",
    "How do you handle missed deadlines on your team?",
    "Describe a difficult decision you made with incomplete data.",
  ],
};

function randomFrom(arr: string[]) {
  return arr[Math.floor(Math.random() * arr.length)];
}

export const QuestionGenerator: React.FC<Props> = ({ question, category, onChange, showControls = true }) => {
  const categories = useMemo(() => Object.keys(QUESTIONS), []);

  const setCategory = (value: string) => {
    const list = QUESTIONS[value] ?? QUESTIONS.General;
    onChange({ category: value, question: question || randomFrom(list) });
  };

  const generate = () => {
    const list = QUESTIONS[category] ?? QUESTIONS.General;
    onChange({ category, question: randomFrom(list) });
  };

  return (
    <section className="rounded-xl border bg-card p-4 shadow-soft w-full max-w-[672px]">
      {showControls && (
        <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-3">
          <div className="flex items-center gap-2 w-full sm:w-auto">
            <span className="text-sm text-muted-foreground">Category</span>
            <Select value={category} onValueChange={setCategory}>
              <SelectTrigger className="w-[180px]"><SelectValue placeholder="Select" /></SelectTrigger>
              <SelectContent>
                {categories.map((c) => (
                  <SelectItem key={c} value={c}>{c}</SelectItem>
                ))}
              </SelectContent>
            </Select>
            <Button onClick={generate} className="ml-1">Generate</Button>
          </div>
        </div>
      )}
      <div className="text-center mt-3 p-3 rounded-md bg-background border text-sm">
        <div className=" text-xs text-muted-foreground mb-1">Question</div>
        <p className="font-bold text-foreground">{question || "Click Generate to get a question."}</p>
      </div>
    </section>
  );
};

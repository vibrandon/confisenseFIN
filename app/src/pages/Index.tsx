import { Link } from 'react-router-dom';
import { Button } from '@/components/ui/button';
const Home = () => (
  <div className="min-h-screen bg-gradient-surface text-foreground flex flex-col">
    <div className="flex-1 flex flex-col items-center justify-center text-center p-4">
      <Link to="/" className="font-heading text-4xl font-semibold text-primary mb-4">ConfiSense</Link>
      <h1 className="text-5xl font-bold mb-6">Interview Confidence Analyzer</h1>
      <p className="max-w-xl mb-8 text-lg text-muted-foreground">
        Record or upload your mock interview answer and get instant feedback.
      </p>
      <Link to="/analyze">
        <Button size="lg" className="rounded-full px-10">
          Start Analyzing Now
        </Button>
      </Link>
    </div>
  </div>
);

export default Home;

import { Link } from 'react-router-dom';
import { Button } from '@/components/ui/button';
import { Upload, Video } from 'lucide-react';

const Analyze = () => (
  <div className="min-h-screen bg-gradient-surface text-foreground flex flex-col">
    <div className="flex-1 flex flex-col items-center justify-center p-4">
      <h1 className="text-4xl font-bold mb-10 text-center">Choose how to begin</h1>
      <div className="flex flex-col md:flex-row gap-8">
        <Link to="/upload">
          <Button size="lg" variant="outline" className="rounded-2xl flex items-center gap-2 px-8 py-6">
            <Upload className="w-5 h-5" /> Upload Video
          </Button>
        </Link>
        <Link to="/record">
          <Button size="lg" variant="outline" className="rounded-2xl flex items-center gap-2 px-8 py-6">
            <Video className="w-5 h-5" /> Record in App
          </Button>
        </Link>
      </div>
    </div>
  </div>
);

export default Analyze;

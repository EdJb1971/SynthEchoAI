import React from 'react';
import { BrowserRouter as Router, Routes, Route, Link } from 'react-router-dom';
import SynthesisPanel from './components/SynthesisPanel';
import VoiceManagementPanel from './components/VoiceManagementPanel';
import TrainingJobsPanel from './components/TrainingJobsPanel';
import BatchSynthesisPanel from './components/BatchSynthesisPanel';
import InBrowserInferencePanel from './components/InBrowserInferencePanel';

function App() {
  return (
    <Router>
      <div className="min-h-screen bg-gray-900 text-gray-100">
        <header className="bg-gray-800 p-4 shadow-md">
          <nav className="container mx-auto flex justify-between items-center">
            <Link to="/" className="text-2xl font-bold text-purple-400">
              SynthEchoAI
            </Link>
            <div className="space-x-4">
              <Link
                to="/"
                className="text-gray-300 hover:text-purple-300 transition duration-150 ease-in-out"
              >
                Synthesis
              </Link>
              <Link
                to="/voices"
                className="text-gray-300 hover:text-purple-300 transition duration-150 ease-in-out"
              >
                Voice Management
              </Link>
              <Link
                to="/training"
                className="text-gray-300 hover:text-purple-300 transition duration-150 ease-in-out"
              >
                Training Jobs
              </Link>
              <Link
                to="/batch-synthesis"
                className="text-gray-300 hover:text-purple-300 transition duration-150 ease-in-out"
              >
                Batch Synthesis
              </Link>
              <Link
                to="/in-browser-inference"
                className="text-gray-300 hover:text-purple-300 transition duration-150 ease-in-out"
              >
                In-Browser Inference
              </Link>
            </div>
          </nav>
        </header>

        <main className="container mx-auto p-8">
          <Routes>
            <Route path="/" element={<SynthesisPanel />} />
            <Route path="/voices" element={<VoiceManagementPanel />} />
            <Route path="/training" element={<TrainingJobsPanel />} />
            <Route path="/batch-synthesis" element={<BatchSynthesisPanel />} />
            <Route path="/in-browser-inference" element={<InBrowserInferencePanel />} />
          </Routes>
        </main>
      </div>
    </Router>
  );
}

export default App;

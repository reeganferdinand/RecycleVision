import React from 'react';
import { Sparkles, Cpu, Layers, ExternalLink } from 'lucide-react';

export default function Header({ activeTab }) {
  const titles = {
    home: {
      title: 'RecycleVision Home',
      subtitle: 'AI-Powered Garbage Image Classification & Waste Segregation',
    },
    dashboard: {
      title: 'Analytics Dashboard',
      subtitle: 'Model Performance Metrics, Evaluation Stats & Class Accuracies',
    },
    single: {
      title: 'Single Image Prediction',
      subtitle: 'Upload any waste item to classify into 12 recyclable categories',
    },
    batch: {
      title: 'Batch Image Prediction',
      subtitle: 'Classify multiple garbage images at once with batch summary statistics',
    },
    folder: {
      title: 'Dataset Evaluation Explorer',
      subtitle: 'Interactive inspection of 15,500+ test predictions and error analysis',
    },
    dispatch: {
      title: 'Municipal Waste Pickup & Collector Dispatch',
      subtitle: 'Upload photo, select nearest municipality or ward, and contact certified collectors',
    },
    info: {
      title: 'Project Information & Specifications',
      subtitle: 'Dataset details, methodology, research outcomes & credits',
    },
  };

  const current = titles[activeTab] || titles.home;

  return (
    <header className="px-8 py-5 border-b border-slate-800 bg-slate-900/60 backdrop-blur-md sticky top-0 z-20 flex items-center justify-between">
      <div>
        <h2 className="text-xl font-bold text-white tracking-tight">{current.title}</h2>
        <p className="text-xs text-slate-400 mt-0.5">{current.subtitle}</p>
      </div>

      <div className="flex items-center gap-3">
        <div className="hidden sm:flex items-center gap-2 px-3 py-1.5 rounded-lg bg-slate-800/80 border border-slate-700/60 text-xs">
          <Layers className="w-3.5 h-3.5 text-emerald-400" />
          <span className="text-slate-300 font-medium">12 Waste Classes</span>
        </div>

        <div className="hidden md:flex items-center gap-2 px-3 py-1.5 rounded-lg bg-emerald-500/10 border border-emerald-500/20 text-xs text-emerald-300">
          <Cpu className="w-3.5 h-3.5 text-emerald-400" />
          <span className="font-semibold">EfficientNetB0 FT (96.99%)</span>
        </div>

        <a
          href="http://localhost:8000/docs"
          target="_blank"
          rel="noopener noreferrer"
          className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700/80 text-xs text-slate-300 transition-colors"
        >
          <span>REST API</span>
          <ExternalLink className="w-3.5 h-3.5 text-slate-400" />
        </a>
      </div>
    </header>
  );
}


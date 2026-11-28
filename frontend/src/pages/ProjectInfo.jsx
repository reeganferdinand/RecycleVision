import React, { useEffect, useState } from 'react';
import { fetchProjectInfo } from '../services/api';
import {
  Info,
  Database,
  Lightbulb,
} from 'lucide-react';

export default function ProjectInfo() {
  const [info, setInfo] = useState(null);

  useEffect(() => {
    fetchProjectInfo().then(setInfo).catch(console.error);
  }, []);

  return (
    <div className="space-y-8 max-w-5xl mx-auto pb-12">
      {/* Overview Header */}
      <div>
        <h1 className="text-2xl font-bold text-white flex items-center gap-2">
          <Info className="w-6 h-6 text-emerald-400" />
          Project Information & Architecture
        </h1>
        <p className="text-sm text-slate-400 mt-1">
          Deep Learning-based Garbage Image Classification System • Technical Reference
        </p>
      </div>

      {/* Dataset & Scope */}
      <section className="p-6 rounded-2xl bg-slate-900 border border-slate-800 space-y-4">
        <h2 className="text-base font-bold text-white flex items-center gap-2">
          <Database className="w-5 h-5 text-emerald-400" />
          Dataset Overview & Split
        </h2>
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 text-xs">
          <div className="p-4 rounded-xl bg-slate-850 border border-slate-800">
            <span className="text-slate-400">Total Images</span>
            <p className="text-xl font-bold text-white mt-1">~15,150</p>
          </div>
          <div className="p-4 rounded-xl bg-slate-850 border border-slate-800">
            <span className="text-slate-400">Waste Classes</span>
            <p className="text-xl font-bold text-white mt-1">12 Categories</p>
          </div>
          <div className="p-4 rounded-xl bg-slate-850 border border-slate-800">
            <span className="text-slate-400">Resolution</span>
            <p className="text-xl font-bold text-white mt-1">224 × 224 px</p>
          </div>
          <div className="p-4 rounded-xl bg-slate-850 border border-slate-800">
            <span className="text-slate-400">Train/Test Ratio</span>
            <p className="text-xl font-bold text-white mt-1">80% / 20%</p>
          </div>
        </div>
      </section>

      {/* Roadmap & Future Enhancements */}
      <section className="p-6 rounded-2xl bg-slate-900 border border-slate-800 space-y-3">
        <h2 className="text-base font-bold text-white flex items-center gap-2">
          <Lightbulb className="w-5 h-5 text-amber-400" />
          Roadmap & Future Enhancements
        </h2>
        <ul className="grid grid-cols-1 sm:grid-cols-2 gap-2.5 text-xs text-slate-300 list-disc list-inside">
          <li>📹 Real-time webcam garbage prediction</li>
          <li>🧠 Explainable AI using Grad-CAM heatmaps</li>
          <li>📱 Progressive Web App (PWA) offline support</li>
          <li>⚡ Edge device deployment with TensorFlow Lite</li>
          <li>♻️ Smart bin IoT hardware integration</li>
          <li>🌐 Multi-lingual waste sorting guides</li>
        </ul>
      </section>
    </div>
  );
}

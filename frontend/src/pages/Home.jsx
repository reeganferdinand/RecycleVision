import React, { useEffect, useState } from 'react';
import { fetchCategories } from '../services/api';
import {
  Recycle,
  Sparkles,
  ArrowRight,
  CheckCircle2,
  Cpu,
  Layers,
  Database,
  ShieldCheck,
  TrendingUp,
} from 'lucide-react';

export default function Home({ setActiveTab }) {
  const [categories, setCategories] = useState([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    fetchCategories()
      .then((data) => {
        setCategories(data);
        setLoading(false);
      })
      .catch((err) => {
        console.error(err);
        setLoading(false);
      });
  }, []);

  const workflowSteps = [
    { title: '1. Raw Dataset', desc: '15,150 images across 12 balanced waste categories' },
    { title: '2. Preprocessing', desc: 'Resizing to 224x224, pixel scaling & RGB normalization' },
    { title: '3. Data Augmentation', desc: 'Random flips, rotations, zooming to prevent overfitting' },
    { title: '4. Model Training', desc: 'Transfer Learning & Fine-Tuning EfficientNetB0 & MobileNet' },
    { title: '5. Comprehensive Eval', desc: 'Confusion matrices, precision-recall & class-wise F1' },
    { title: '6. Production Web Deployment', desc: 'React 19 + FastAPI RESTful real-time inference' },
  ];

  return (
    <div className="space-y-8 max-w-7xl mx-auto pb-12">
      {/* Hero Banner */}
      <div className="relative overflow-hidden rounded-3xl bg-gradient-to-r from-slate-900 via-emerald-950/40 to-slate-900 border border-emerald-500/20 p-8 sm:p-10 shadow-2xl">
        <div className="relative z-10 max-w-3xl">
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-emerald-500/10 border border-emerald-500/30 text-emerald-400 text-xs font-semibold mb-4">
            <Sparkles className="w-3.5 h-3.5" />
            <span>Deep Learning Waste Segregation Platform</span>
          </div>
          <h1 className="text-3xl sm:text-5xl font-extrabold text-white tracking-tight leading-tight">
            AI-Driven Garbage Image Classification System
          </h1>
          <p className="text-slate-300 text-base sm:text-lg mt-4 leading-relaxed">
            RecycleVision classifies waste images automatically into{' '}
            <strong className="text-white">12 recyclable categories</strong> using Transfer Learning
            and Fine-Tuned Convolutional Neural Networks, achieving an outstanding{' '}
            <strong className="text-emerald-400">96.99% accuracy</strong>.
          </p>

          <div className="flex flex-wrap gap-4 mt-8">
            <button
              onClick={() => setActiveTab('single')}
              className="flex items-center gap-2 px-6 py-3 rounded-xl bg-emerald-500 hover:bg-emerald-400 text-slate-950 font-semibold text-sm shadow-lg shadow-emerald-500/25 transition-all"
            >
              <span>Test Single Image</span>
              <ArrowRight className="w-4 h-4" />
            </button>
            <button
              onClick={() => setActiveTab('dashboard')}
              className="flex items-center gap-2 px-6 py-3 rounded-xl bg-slate-800 hover:bg-slate-700 text-white font-medium text-sm border border-slate-700 transition-all"
            >
              <span>View Analytics Dashboard</span>
            </button>
          </div>
        </div>

        {/* Background decorative glow */}
        <div className="absolute -right-20 -bottom-20 w-96 h-96 bg-emerald-500/10 rounded-full blur-3xl pointer-events-none" />
      </div>

      {/* Production Model Spotlight & Key Stats */}
      <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
        <div className="p-5 rounded-2xl bg-slate-900/80 border border-slate-800">
          <div className="flex items-center justify-between text-slate-400 text-xs">
            <span>Production Architecture</span>
            <Cpu className="w-4 h-4 text-emerald-400" />
          </div>
          <div className="mt-3">
            <span className="text-xl font-bold text-white">EfficientNetB0 (FT)</span>
            <p className="text-xs text-emerald-400 font-medium mt-1">Transfer Learning + Fine-Tuned</p>
          </div>
        </div>

        <div className="p-5 rounded-2xl bg-slate-900/80 border border-slate-800">
          <div className="flex items-center justify-between text-slate-400 text-xs">
            <span>Overall Test Accuracy</span>
            <TrendingUp className="w-4 h-4 text-teal-400" />
          </div>
          <div className="mt-3">
            <span className="text-3xl font-extrabold text-white">96.99%</span>
            <p className="text-xs text-slate-400 mt-1">Across 3,030 test images</p>
          </div>
        </div>

        <div className="p-5 rounded-2xl bg-slate-900/80 border border-slate-800">
          <div className="flex items-center justify-between text-slate-400 text-xs">
            <span>Macro F1 Score</span>
            <ShieldCheck className="w-4 h-4 text-blue-400" />
          </div>
          <div className="mt-3">
            <span className="text-3xl font-extrabold text-white">0.9620</span>
            <p className="text-xs text-slate-400 mt-1">Balanced multi-class precision</p>
          </div>
        </div>

        <div className="p-5 rounded-2xl bg-slate-900/80 border border-slate-800">
          <div className="flex items-center justify-between text-slate-400 text-xs">
            <span>Waste Categories</span>
            <Layers className="w-4 h-4 text-purple-400" />
          </div>
          <div className="mt-3">
            <span className="text-3xl font-extrabold text-white">12 Classes</span>
            <p className="text-xs text-slate-400 mt-1">From Batteries to Plastics</p>
          </div>
        </div>
      </div>

      {/* 12 Supported Categories */}
      <section className="space-y-4">
        <div className="flex items-center justify-between">
          <div>
            <h2 className="text-xl font-bold text-white">12 Recyclable Waste Categories</h2>
            <p className="text-xs text-slate-400 mt-0.5">
              Trained to recognize diverse materials and provide actionable disposal instructions
            </p>
          </div>
        </div>

        <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-6 gap-3">
          {categories.map((cat) => (
            <div
              key={cat.id}
              className="p-4 rounded-xl bg-slate-900/70 border border-slate-800 hover:border-emerald-500/30 transition-all hover:-translate-y-0.5 group flex flex-col justify-between"
            >
              <div>
                <div className="text-3xl mb-2">{cat.icon}</div>
                <h3 className="font-bold text-sm text-white group-hover:text-emerald-400 transition-colors">
                  {cat.name}
                </h3>
                <span
                  className={`inline-block text-[10px] font-semibold px-2 py-0.5 rounded-full mt-1.5 ${
                    cat.recyclable
                      ? 'bg-emerald-500/10 text-emerald-400 border border-emerald-500/20'
                      : 'bg-red-500/10 text-red-400 border border-red-500/20'
                  }`}
                >
                  {cat.recyclable ? 'Recyclable' : 'Landfill / Residual'}
                </span>
              </div>
              <p className="text-[11px] text-slate-400 mt-2 line-clamp-2">{cat.instructions}</p>
            </div>
          ))}
        </div>
      </section>

      {/* ML Lifecycle Pipeline */}
      <section className="p-6 rounded-2xl bg-slate-900/50 border border-slate-800 space-y-4">
        <h2 className="text-lg font-bold text-white flex items-center gap-2">
          <Database className="w-5 h-5 text-emerald-400" />
          End-to-End Machine Learning Pipeline
        </h2>

        <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 lg:grid-cols-6 gap-3 pt-2">
          {workflowSteps.map((step, idx) => (
            <div
              key={idx}
              className="p-3.5 rounded-xl bg-slate-850/60 border border-slate-800/80 relative flex flex-col justify-between"
            >
              <div>
                <h4 className="text-xs font-bold text-emerald-400">{step.title}</h4>
                <p className="text-[11px] text-slate-300 mt-1 leading-snug">{step.desc}</p>
              </div>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}


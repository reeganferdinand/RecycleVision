import React from 'react';
import {
  Home,
  LayoutDashboard,
  Camera,
  Image as ImageIcon,
  FolderTree,
  Truck,
  Info,
  Recycle,
  Sparkles,
  Server,
  ExternalLink,
} from 'lucide-react';

export default function Sidebar({ activeTab, setActiveTab, apiOnline }) {
  const menuItems = [
    { id: 'home', label: 'Home', icon: Home, desc: 'Overview & Categories' },
    { id: 'dashboard', label: 'Dashboard', icon: LayoutDashboard, desc: 'Metrics & Performance' },
    { id: 'single', label: 'Single Prediction', icon: Camera, desc: 'Classify One Image' },
    { id: 'batch', label: 'Batch Prediction', icon: ImageIcon, desc: 'Classify Multiple Images' },
    { id: 'folder', label: 'Folder Explorer', icon: FolderTree, desc: 'Dataset Evaluation View' },
    { id: 'dispatch', label: 'Municipal Pickup', icon: Truck, desc: 'CCMC & Garbage Collector' },
    { id: 'info', label: 'Project Info', icon: Info, desc: 'Dataset & Roadmap' },
  ];

  return (
    <aside className="w-72 bg-slate-900 border-r border-slate-800 flex flex-col justify-between shrink-0 min-h-screen p-4">
      {/* Brand Header */}
      <div>
        <div className="flex items-center gap-3 px-3 py-4 mb-4 border-b border-slate-800">
          <div className="w-10 h-10 rounded-xl bg-gradient-to-tr from-emerald-500 to-teal-400 flex items-center justify-center shadow-lg shadow-emerald-500/20">
            <Recycle className="w-6 h-6 text-slate-950 font-bold" />
          </div>
          <div>
            <h1 className="text-lg font-bold text-white tracking-tight flex items-center gap-1.5">
              RecycleVision
              <span className="text-[10px] uppercase font-semibold px-1.5 py-0.5 rounded bg-emerald-500/10 text-emerald-400 border border-emerald-500/20">
                Web
              </span>
            </h1>
            <p className="text-xs text-slate-400">Garbage Image Classification</p>
          </div>
        </div>

        {/* Navigation Items */}
        <nav className="space-y-1">
          {menuItems.map((item) => {
            const Icon = item.icon;
            const isActive = activeTab === item.id;
            return (
              <button
                key={item.id}
                onClick={() => setActiveTab(item.id)}
                className={`w-full flex items-center gap-3 px-3.5 py-2.5 rounded-xl text-left text-sm font-medium transition-all duration-200 group ${
                  isActive
                    ? 'bg-emerald-500/10 text-emerald-400 border border-emerald-500/30 shadow-sm shadow-emerald-950'
                    : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/60'
                }`}
              >
                <Icon
                  className={`w-4 h-4 transition-transform group-hover:scale-110 ${
                    isActive ? 'text-emerald-400' : 'text-slate-400'
                  }`}
                />
                <div className="flex-1">
                  <span className="block leading-tight">{item.label}</span>
                </div>
              </button>
            );
          })}
        </nav>
      </div>

      {/* Model & Backend Status Widget */}
      <div className="pt-4 border-t border-slate-800/80 space-y-3">
        {/* Best Model Highlight Box */}
        <div className="p-3.5 rounded-xl bg-gradient-to-br from-slate-800/70 to-slate-800/30 border border-slate-700/60">
          <div className="flex items-center gap-2 mb-1.5">
            <Sparkles className="w-4 h-4 text-amber-400" />
            <span className="text-xs font-semibold text-slate-200">Production Model</span>
          </div>
          <p className="text-xs font-bold text-white">EfficientNetB0 (FT)</p>
          <div className="flex items-center justify-between mt-2 pt-2 border-t border-slate-700/50 text-[11px] text-slate-400">
            <span>Accuracy:</span>
            <span className="font-semibold text-emerald-400">96.99%</span>
          </div>
        </div>

        {/* Backend Status */}
        <div className="flex items-center justify-between px-3 py-2 rounded-lg bg-slate-950/60 border border-slate-800 text-xs">
          <div className="flex items-center gap-2">
            <span
              className={`w-2 h-2 rounded-full ${
                apiOnline ? 'bg-emerald-400 shadow-sm shadow-emerald-400 animate-pulse' : 'bg-amber-400'
              }`}
            />
            <span className="text-slate-400 font-medium">FastAPI Server</span>
          </div>
          <a
            href="http://localhost:8000/docs"
            target="_blank"
            rel="noopener noreferrer"
            className="text-[11px] text-emerald-400 hover:text-emerald-300 flex items-center gap-1"
            title="Swagger API Documentation"
          >
            <span>/docs</span>
            <ExternalLink className="w-3 h-3" />
          </a>
        </div>
      </div>
    </aside>
  );
}


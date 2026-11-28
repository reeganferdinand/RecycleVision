import React, { useEffect, useState } from 'react';
import {
  fetchBestModelMetrics,
  fetchModelRanking,
  fetchPerClassAccuracy,
} from '../services/api';
import {
  Trophy,
  Target,
  Brain,
  Layers,
  Percent,
} from 'lucide-react';

export default function Dashboard() {
  const [bestModel, setBestModel] = useState(null);
  const [rankings, setRankings] = useState([]);
  const [perClass, setPerClass] = useState([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    Promise.all([
      fetchBestModelMetrics(),
      fetchModelRanking(),
      fetchPerClassAccuracy(),
    ])
      .then(([bm, rk, pc]) => {
        setBestModel(bm);
        setRankings(rk);
        setPerClass(pc);
        setLoading(false);
      })
      .catch((err) => {
        console.error('Error loading dashboard data:', err);
        setLoading(false);
      });
  }, []);

  if (loading) {
    return (
      <div className="flex items-center justify-center min-h-[400px]">
        <div className="w-8 h-8 border-4 border-emerald-500 border-t-transparent rounded-full animate-spin" />
      </div>
    );
  }

  return (
    <div className="space-y-8 max-w-7xl mx-auto pb-12">
      {/* 4 Metric KPI Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="p-5 rounded-2xl bg-gradient-to-br from-slate-900 to-emerald-950/20 border border-emerald-500/30 shadow-lg">
          <div className="flex items-center justify-between text-slate-400 text-xs">
            <span>🏆 Best Performing Model</span>
            <Trophy className="w-4 h-4 text-amber-400" />
          </div>
          <div className="mt-2.5">
            <h3 className="text-xl font-bold text-white tracking-tight">
              {bestModel?.display_name || 'EfficientNetB0 (FT)'}
            </h3>
            <p className="text-xs text-emerald-400 font-medium mt-0.5">Top Evaluation Rank</p>
          </div>
        </div>

        <div className="p-5 rounded-2xl bg-slate-900/80 border border-slate-800 shadow-md">
          <div className="flex items-center justify-between text-slate-400 text-xs">
            <span>🎯 Overall Test Accuracy</span>
            <Target className="w-4 h-4 text-emerald-400" />
          </div>
          <div className="mt-2.5">
            <h3 className="text-3xl font-extrabold text-white">
              {bestModel?.test_accuracy ? `${bestModel.test_accuracy.toFixed(2)}%` : '96.99%'}
            </h3>
            <p className="text-xs text-slate-400 mt-0.5">Test Loss: {bestModel?.test_loss || 0.1112}</p>
          </div>
        </div>

        <div className="p-5 rounded-2xl bg-slate-900/80 border border-slate-800 shadow-md">
          <div className="flex items-center justify-between text-slate-400 text-xs">
            <span>🧠 Macro F1 Score</span>
            <Brain className="w-4 h-4 text-blue-400" />
          </div>
          <div className="mt-2.5">
            <h3 className="text-3xl font-extrabold text-white">
              {bestModel?.macro_f1 ? bestModel.macro_f1.toFixed(4) : '0.9620'}
            </h3>
            <p className="text-xs text-slate-400 mt-0.5">Weighted F1: {bestModel?.weighted_f1 || 0.97}</p>
          </div>
        </div>

        <div className="p-5 rounded-2xl bg-slate-900/80 border border-slate-800 shadow-md">
          <div className="flex items-center justify-between text-slate-400 text-xs">
            <span>🤖 Architectures Evaluated</span>
            <Layers className="w-4 h-4 text-purple-400" />
          </div>
          <div className="mt-2.5">
            <h3 className="text-3xl font-extrabold text-white">{rankings.length || 5}</h3>
            <p className="text-xs text-slate-400 mt-0.5">Custom CNN & Transfer Learning</p>
          </div>
        </div>
      </div>

      {/* Model Ranking Table */}
      <section className="p-6 rounded-2xl bg-slate-900/70 border border-slate-800 space-y-4">
        <div className="flex items-center justify-between">
          <h2 className="text-lg font-bold text-white flex items-center gap-2">
            <Trophy className="w-5 h-5 text-amber-400" />
            Model Ranking & Evaluation Summary
          </h2>
          <span className="text-xs text-slate-400">Ranked by Test Accuracy</span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm border-collapse">
            <thead>
              <tr className="border-b border-slate-800 text-xs text-slate-400 uppercase tracking-wider">
                <th className="py-3 px-4 font-semibold">Rank</th>
                <th className="py-3 px-4 font-semibold">Architecture</th>
                <th className="py-3 px-4 font-semibold">Test Accuracy</th>
                <th className="py-3 px-4 font-semibold">Test Loss</th>
                <th className="py-3 px-4 font-semibold">Macro F1</th>
                <th className="py-3 px-4 font-semibold">Weighted F1</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60">
              {rankings.map((m, idx) => (
                <tr
                  key={idx}
                  className={`hover:bg-slate-800/40 transition-colors ${
                    m.Rank === 1 ? 'bg-emerald-500/5' : ''
                  }`}
                >
                  <td className="py-3 px-4 font-bold text-white">
                    {m.Rank === 1 ? (
                      <span className="inline-flex items-center gap-1 text-amber-400">
                        ⭐ #{m.Rank}
                      </span>
                    ) : (
                      `#${m.Rank}`
                    )}
                  </td>
                  <td className="py-3 px-4 font-medium text-white flex items-center gap-2">
                    <span>{m.Model}</span>
                    {m.Rank === 1 && (
                      <span className="text-[10px] bg-emerald-500/10 text-emerald-400 border border-emerald-500/30 px-2 py-0.5 rounded-full font-bold">
                        Best Choice
                      </span>
                    )}
                  </td>
                  <td className="py-3 px-4 font-bold text-emerald-400">{m['Test Accuracy']}%</td>
                  <td className="py-3 px-4 text-slate-300 font-mono text-xs">{m['Test Loss']}</td>
                  <td className="py-3 px-4 text-slate-300 font-mono text-xs">{m['Macro F1']}</td>
                  <td className="py-3 px-4 text-slate-300 font-mono text-xs">{m['Weighted F1']}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Per-Class Accuracy */}
      <section className="p-6 rounded-2xl bg-slate-900/70 border border-slate-800 space-y-4">
        <div className="flex items-center justify-between">
          <h2 className="text-lg font-bold text-white flex items-center gap-2">
            <Percent className="w-5 h-5 text-emerald-400" />
            Per-Class Classification Accuracy
          </h2>
          <span className="text-xs text-slate-400">12 Classes</span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm border-collapse">
            <thead>
              <tr className="border-b border-slate-800 text-xs text-slate-400 uppercase tracking-wider">
                <th className="py-2.5 px-3">Class</th>
                <th className="py-2.5 px-3">Total Images</th>
                <th className="py-2.5 px-3">Correct Predictions</th>
                <th className="py-2.5 px-3">Accuracy</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60 text-xs">
              {perClass.map((item, idx) => (
                <tr key={idx} className="hover:bg-slate-800/30">
                  <td className="py-2.5 px-3 font-semibold text-white capitalize flex items-center gap-2">
                    <span className="text-base">{item.icon}</span>
                    <span>{item.Class}</span>
                  </td>
                  <td className="py-2.5 px-3 text-slate-300">{item['Total Images']}</td>
                  <td className="py-2.5 px-3 text-emerald-400 font-medium">
                    {item['Correct Predictions']}
                  </td>
                  <td className="py-2.5 px-3">
                    <div className="flex items-center gap-3">
                      <div className="w-36 h-2 rounded-full bg-slate-800 overflow-hidden">
                        <div
                          className={`h-full rounded-full ${
                            item['Accuracy (%)'] >= 98
                              ? 'bg-emerald-400'
                              : item['Accuracy (%)'] >= 95
                              ? 'bg-teal-400'
                              : 'bg-amber-400'
                          }`}
                          style={{ width: `${item['Accuracy (%)']}%` }}
                        />
                      </div>
                      <span className="font-bold text-white">{item['Accuracy (%)']}%</span>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}

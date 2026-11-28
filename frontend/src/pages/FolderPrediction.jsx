import React, { useEffect, useState } from 'react';
import { fetchFolderPredictions, fetchCategories } from '../services/api';
import {
  FolderTree,
  Search,
  Filter,
  CheckCircle2,
  XCircle,
  Download,
  ChevronLeft,
  ChevronRight,
  Database,
} from 'lucide-react';

export default function FolderPrediction() {
  const [data, setData] = useState(null);
  const [categories, setCategories] = useState([]);
  const [page, setPage] = useState(1);
  const [pageSize, setPageSize] = useState(25);
  const [selectedCategory, setSelectedCategory] = useState('all');
  const [selectedStatus, setSelectedStatus] = useState('all');
  const [searchQuery, setSearchQuery] = useState('');
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    fetchCategories().then(setCategories).catch(console.error);
  }, []);

  useEffect(() => {
    setLoading(true);
    fetchFolderPredictions(page, pageSize, selectedCategory, selectedStatus, searchQuery)
      .then((res) => {
        setData(res);
        setLoading(false);
      })
      .catch((err) => {
        console.error('Error fetching folder data:', err);
        setLoading(false);
      });
  }, [page, pageSize, selectedCategory, selectedStatus, searchQuery]);

  const handleSearchChange = (e) => {
    setSearchQuery(e.target.value);
    setPage(1);
  };

  const exportTableCSV = () => {
    if (!data || !data.items) return;
    let csv = 'Image,Actual Class,Predicted Class,Confidence (%),Correct\n';
    data.items.forEach((item) => {
      csv += `"${item.Image}","${item['Actual Class']}","${item['Predicted Class']}",${item['Confidence (%)']},"${item.Correct}"\n`;
    });

    const encodedUri = encodeURI('data:text/csv;charset=utf-8,' + csv);
    const link = document.createElement('a');
    link.setAttribute('href', encodedUri);
    link.setAttribute('download', `recyclevision_dataset_predictions_page_${page}.csv`);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  return (
    <div className="space-y-6 max-w-7xl mx-auto pb-12">
      {/* Header */}
      <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white flex items-center gap-2">
            <FolderTree className="w-6 h-6 text-emerald-400" />
            Dataset Evaluation Explorer
          </h1>
          <p className="text-sm text-slate-400 mt-1">
            Browse and query the comprehensive evaluation logs containing 15,500+ classified images
            from the test dataset.
          </p>
        </div>

        <button
          onClick={exportTableCSV}
          className="flex items-center gap-1.5 px-4 py-2 rounded-xl bg-slate-800 hover:bg-slate-750 text-xs font-semibold text-white border border-slate-700 transition-colors"
        >
          <Download className="w-3.5 h-3.5 text-emerald-400" />
          <span>Export Current Page (CSV)</span>
        </button>
      </div>

      {/* Filter and Search Bar */}
      <div className="p-4 rounded-2xl bg-slate-900 border border-slate-800 flex flex-wrap items-center gap-4">
        {/* Search Input */}
        <div className="flex-1 min-w-[220px] relative">
          <Search className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
          <input
            type="text"
            placeholder="Search image name or class..."
            value={searchQuery}
            onChange={handleSearchChange}
            className="w-full bg-slate-800/80 border border-slate-700/80 rounded-xl pl-9 pr-3 py-2 text-xs text-white placeholder-slate-400 focus:outline-none focus:border-emerald-500"
          />
        </div>

        {/* Category Filter */}
        <div className="flex items-center gap-2 text-xs">
          <span className="text-slate-400">Category:</span>
          <select
            value={selectedCategory}
            onChange={(e) => {
              setSelectedCategory(e.target.value);
              setPage(1);
            }}
            className="bg-slate-800 border border-slate-700 rounded-xl px-3 py-2 text-slate-200 text-xs focus:outline-none"
          >
            <option value="all">All Categories</option>
            {categories.map((c) => (
              <option key={c.id} value={c.id}>
                {c.name}
              </option>
            ))}
          </select>
        </div>

        {/* Status Filter */}
        <div className="flex items-center gap-2 text-xs">
          <span className="text-slate-400">Prediction Status:</span>
          <select
            value={selectedStatus}
            onChange={(e) => {
              setSelectedStatus(e.target.value);
              setPage(1);
            }}
            className="bg-slate-800 border border-slate-700 rounded-xl px-3 py-2 text-slate-200 text-xs focus:outline-none"
          >
            <option value="all">All Results</option>
            <option value="correct">Correct Only (96.99%)</option>
            <option value="incorrect">Misclassified Only</option>
          </select>
        </div>

        {/* Total Badge */}
        <div className="text-xs text-slate-400 ml-auto flex items-center gap-1.5">
          <Database className="w-3.5 h-3.5 text-emerald-400" />
          <span>{data?.total_items?.toLocaleString() || 0} Records</span>
        </div>
      </div>

      {/* Table */}
      <div className="rounded-2xl bg-slate-900 border border-slate-800 overflow-hidden shadow-lg">
        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm border-collapse">
            <thead>
              <tr className="border-b border-slate-800 text-xs text-slate-400 uppercase tracking-wider bg-slate-850/50">
                <th className="py-3 px-4 font-semibold">Image Filename</th>
                <th className="py-3 px-4 font-semibold">Ground Truth Class</th>
                <th className="py-3 px-4 font-semibold">Predicted Category</th>
                <th className="py-3 px-4 font-semibold">Confidence</th>
                <th className="py-3 px-4 font-semibold text-center">Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60 text-xs">
              {loading ? (
                <tr>
                  <td colSpan={5} className="py-12 text-center text-slate-400">
                    <div className="w-6 h-6 border-2 border-emerald-500 border-t-transparent rounded-full animate-spin mx-auto mb-2" />
                    <span>Loading evaluation records...</span>
                  </td>
                </tr>
              ) : data?.items?.length === 0 ? (
                <tr>
                  <td colSpan={5} className="py-10 text-center text-slate-400">
                    No predictions match the selected filters.
                  </td>
                </tr>
              ) : (
                data?.items?.map((row, idx) => (
                  <tr key={idx} className="hover:bg-slate-800/40 transition-colors">
                    <td className="py-3 px-4 font-mono text-slate-300">{row.Image}</td>
                    <td className="py-3 px-4 capitalize font-medium text-slate-200">
                      {row['Actual Class']}
                    </td>
                    <td className="py-3 px-4 capitalize font-semibold text-white flex items-center gap-2">
                      <span>{row.icon}</span>
                      <span>{row['Predicted Class']}</span>
                    </td>
                    <td className="py-3 px-4">
                      <span className="font-bold text-emerald-400">{row['Confidence (%)']}%</span>
                    </td>
                    <td className="py-3 px-4 text-center">
                      {row.Correct ? (
                        <span className="inline-flex items-center gap-1 text-emerald-400 font-medium px-2 py-0.5 rounded-full bg-emerald-500/10 border border-emerald-500/20 text-[11px]">
                          <CheckCircle2 className="w-3 h-3" />
                          <span>Correct</span>
                        </span>
                      ) : (
                        <span className="inline-flex items-center gap-1 text-red-400 font-medium px-2 py-0.5 rounded-full bg-red-500/10 border border-red-500/20 text-[11px]">
                          <XCircle className="w-3 h-3" />
                          <span>Incorrect</span>
                        </span>
                      )}
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>

        {/* Pagination Bar */}
        <div className="p-4 border-t border-slate-800 flex items-center justify-between text-xs text-slate-400">
          <div>
            Showing Page <strong className="text-white">{data?.page || 1}</strong> of{' '}
            <strong className="text-white">{data?.total_pages || 1}</strong>
          </div>

          <div className="flex items-center gap-2">
            <button
              onClick={() => setPage((p) => Math.max(p - 1, 1))}
              disabled={page <= 1 || loading}
              className="p-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 disabled:opacity-40 transition-colors"
            >
              <ChevronLeft className="w-4 h-4" />
            </button>
            <span className="px-2 text-white font-medium">{page}</span>
            <button
              onClick={() => setPage((p) => Math.min(p + 1, data?.total_pages || 1))}
              disabled={page >= (data?.total_pages || 1) || loading}
              className="p-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 disabled:opacity-40 transition-colors"
            >
              <ChevronRight className="w-4 h-4" />
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}


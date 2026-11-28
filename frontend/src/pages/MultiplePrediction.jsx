import React, { useState } from 'react';
import { predictBatchImages } from '../services/api';
import {
  UploadCloud,
  Images,
  Download,
  Filter,
  CheckCircle2,
  Trash2,
  Sparkles,
  AlertCircle,
} from 'lucide-react';

export default function MultiplePrediction() {
  const [files, setFiles] = useState([]);
  const [loading, setLoading] = useState(false);
  const [batchData, setBatchData] = useState(null);
  const [filterCategory, setFilterCategory] = useState('all');
  const [error, setError] = useState(null);

  const handleFilesSelect = (e) => {
    const selected = Array.from(e.target.files);
    if (selected.length > 0) {
      setFiles((prev) => [...prev, ...selected]);
      setBatchData(null);
      setError(null);
    }
  };

  const handleRunBatch = async () => {
    if (files.length === 0) return;
    setLoading(true);
    setError(null);

    try {
      const data = await predictBatchImages(files);
      setBatchData(data);
    } catch (err) {
      console.error(err);
      setError('Batch prediction failed. Make sure the backend server is active.');
    } finally {
      setLoading(false);
    }
  };

  const clearAll = () => {
    setFiles([]);
    setBatchData(null);
    setError(null);
  };

  const exportCSV = () => {
    if (!batchData || !batchData.predictions) return;
    let csv = 'Filename,Predicted Class,Confidence (%),Recyclable,Disposal Bin\n';
    batchData.predictions.forEach((p) => {
      csv += `"${p.filename}","${p.predicted_class}",${p.confidence},"${p.is_recyclable}","${p.bin}"\n`;
    });

    const encodedUri = encodeURI('data:text/csv;charset=utf-8,' + csv);
    const link = document.createElement('a');
    link.setAttribute('href', encodedUri);
    link.setAttribute('download', `recyclevision_batch_predictions_${Date.now()}.csv`);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  const filteredPredictions = batchData?.predictions.filter((p) => {
    if (filterCategory === 'all') return true;
    return p.predicted_class.toLowerCase() === filterCategory.toLowerCase();
  });

  return (
    <div className="space-y-8 max-w-7xl mx-auto pb-12">
      <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white flex items-center gap-2">
            <Images className="w-6 h-6 text-emerald-400" />
            Batch Garbage Image Classification
          </h1>
          <p className="text-sm text-slate-400 mt-1">
            Upload multiple garbage images simultaneously to classify each item and view collective
            breakdown.
          </p>
        </div>

        {files.length > 0 && (
          <button
            onClick={clearAll}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-slate-800 hover:bg-slate-700 text-xs text-red-400 border border-slate-700 transition-colors"
          >
            <Trash2 className="w-3.5 h-3.5" />
            <span>Clear Batch ({files.length})</span>
          </button>
        )}
      </div>

      {/* Upload Box */}
      <div className="border-2 border-dashed border-slate-700 hover:border-emerald-500/40 rounded-3xl p-8 bg-slate-900/40 text-center transition-all flex flex-col items-center justify-center">
        <div className="w-14 h-14 rounded-2xl bg-emerald-500/10 border border-emerald-500/20 flex items-center justify-center text-emerald-400 mb-3">
          <UploadCloud className="w-7 h-7" />
        </div>
        <h3 className="text-base font-semibold text-white">Select multiple images for batching</h3>
        <p className="text-xs text-slate-400 mt-1 mb-4">
          Upload 2 to 50 images at once (JPEG, PNG, WEBP)
        </p>

        <label className="cursor-pointer px-5 py-2.5 rounded-xl bg-slate-800 hover:bg-slate-700 text-xs font-semibold text-white border border-slate-700 transition-colors">
          <span>Choose Image Files</span>
          <input
            type="file"
            multiple
            accept="image/*"
            onChange={handleFilesSelect}
            className="hidden"
          />
        </label>

        {files.length > 0 && !batchData && (
          <div className="mt-6 flex items-center gap-3">
            <button
              onClick={handleRunBatch}
              disabled={loading}
              className="px-6 py-2.5 rounded-xl bg-emerald-500 hover:bg-emerald-400 text-slate-950 font-bold text-xs shadow-lg shadow-emerald-500/20 transition-all flex items-center gap-2"
            >
              {loading ? (
                <>
                  <div className="w-3.5 h-3.5 border-2 border-slate-950 border-t-transparent rounded-full animate-spin" />
                  <span>Processing {files.length} images...</span>
                </>
              ) : (
                <>
                  <Sparkles className="w-4 h-4" />
                  <span>Classify All {files.length} Images</span>
                </>
              )}
            </button>
          </div>
        )}

        {error && (
          <div className="mt-4 p-3 rounded-xl bg-red-500/10 border border-red-500/20 text-xs text-red-400 flex items-center gap-2">
            <AlertCircle className="w-4 h-4" />
            <span>{error}</span>
          </div>
        )}
      </div>

      {/* Batch Summary Stats */}
      {batchData && (
        <div className="space-y-6">
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
            <div className="p-5 rounded-2xl bg-slate-900 border border-slate-800">
              <span className="text-xs text-slate-400">Total Classified Images</span>
              <h3 className="text-3xl font-extrabold text-white mt-1">
                {batchData.total_images}
              </h3>
            </div>

            <div className="p-5 rounded-2xl bg-slate-900 border border-slate-800">
              <span className="text-xs text-slate-400">Average Confidence Score</span>
              <h3 className="text-3xl font-extrabold text-emerald-400 mt-1">
                {batchData.average_confidence}%
              </h3>
            </div>

            <div className="p-5 rounded-2xl bg-slate-900 border border-slate-800">
              <span className="text-xs text-slate-400">Dominant Category</span>
              <h3 className="text-2xl font-extrabold text-white mt-1 truncate">
                {batchData.dominant_category}
              </h3>
            </div>
          </div>

          {/* Filter Bar & Export */}
          <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4 p-4 rounded-2xl bg-slate-900/60 border border-slate-800">
            <div className="flex items-center gap-2 text-xs">
              <Filter className="w-4 h-4 text-slate-400" />
              <span className="text-slate-400">Filter Category:</span>
              <select
                value={filterCategory}
                onChange={(e) => setFilterCategory(e.target.value)}
                className="bg-slate-800 border border-slate-700 rounded-lg px-2.5 py-1 text-slate-200 text-xs focus:outline-none"
              >
                <option value="all">All Categories ({batchData.total_images})</option>
                {Object.keys(batchData.category_counts || {}).map((cat) => (
                  <option key={cat} value={cat}>
                    {cat} ({batchData.category_counts[cat]})
                  </option>
                ))}
              </select>
            </div>

            <button
              onClick={exportCSV}
              className="flex items-center gap-1.5 px-4 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-xs font-semibold text-white border border-slate-700 transition-colors"
            >
              <Download className="w-3.5 h-3.5 text-emerald-400" />
              <span>Export Batch CSV</span>
            </button>
          </div>

          {/* Cards Grid */}
          <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 lg:grid-cols-4 gap-4">
            {filteredPredictions?.map((item, idx) => (
              <div
                key={idx}
                className="p-4 rounded-2xl bg-slate-900/80 border border-slate-800 hover:border-slate-700 transition-all flex flex-col justify-between"
              >
                <div>
                  <div className="flex items-start justify-between">
                    <span className="text-3xl">{item.icon}</span>
                    <span
                      className={`text-[10px] font-bold px-2 py-0.5 rounded-full ${
                        item.is_recyclable
                          ? 'bg-emerald-500/10 text-emerald-400 border border-emerald-500/20'
                          : 'bg-red-500/10 text-red-400 border border-red-500/20'
                      }`}
                    >
                      {item.is_recyclable ? 'Recyclable' : 'Trash'}
                    </span>
                  </div>

                  <h4 className="text-base font-bold text-white mt-3">{item.predicted_class}</h4>
                  <p className="text-[11px] text-slate-400 truncate mt-0.5" title={item.filename}>
                    {item.filename}
                  </p>
                </div>

                <div className="mt-4 pt-3 border-t border-slate-800/80 flex items-center justify-between text-xs">
                  <span className="text-slate-400">Confidence</span>
                  <span className="font-extrabold text-emerald-400">{item.confidence}%</span>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}


import React, { useState } from 'react';
import { predictSingleImage } from '../services/api';
import {
  Upload,
  Camera,
  CheckCircle2,
  AlertTriangle,
  Download,
  Info,
  Sparkles,
  FileText,
  RotateCcw,
} from 'lucide-react';

export default function SinglePrediction() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const handleFileChange = (e) => {
    const file = e.target.files[0];
    if (file) {
      setSelectedFile(file);
      setPreviewUrl(URL.createObjectURL(file));
      setResult(null);
      setError(null);
    }
  };

  const handleDrop = (e) => {
    e.preventDefault();
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      const file = e.dataTransfer.files[0];
      setSelectedFile(file);
      setPreviewUrl(URL.createObjectURL(file));
      setResult(null);
      setError(null);
    }
  };

  const handlePredict = async () => {
    if (!selectedFile) return;
    setLoading(true);
    setError(null);

    try {
      const data = await predictSingleImage(selectedFile);
      setResult(data);
    } catch (err) {
      console.error(err);
      setError('Prediction failed. Please ensure the backend is running.');
    } finally {
      setLoading(false);
    }
  };

  const handleReset = () => {
    setSelectedFile(null);
    setPreviewUrl(null);
    setResult(null);
    setError(null);
  };

  const downloadCSV = () => {
    if (!result) return;
    const csvContent =
      'data:text/csv;charset=utf-8,' +
      'Attribute,Value\n' +
      `Filename,"${result.filename}"\n` +
      `Predicted Class,"${result.predicted_class}"\n` +
      `Confidence,"${result.confidence}%"\n` +
      `Recyclable,"${result.is_recyclable}"\n` +
      `Disposal Bin,"${result.bin}"\n` +
      `Disposal Instructions,"${result.instructions}"\n` +
      `Image Dimensions,"${result.image_info?.width}x${result.image_info?.height}"\n`;

    const encodedUri = encodeURI(csvContent);
    const link = document.createElement('a');
    link.setAttribute('href', encodedUri);
    link.setAttribute('download', `prediction_${result.predicted_class.toLowerCase()}.csv`);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  return (
    <div className="space-y-8 max-w-6xl mx-auto pb-12">
      {/* Page Header */}
      <div>
        <h1 className="text-2xl font-bold text-white flex items-center gap-2">
          <Camera className="w-6 h-6 text-emerald-400" />
          Single Garbage Image Classification
        </h1>
        <p className="text-sm text-slate-400 mt-1">
          Upload any garbage or recyclable item image to identify its waste category and proper
          disposal guide.
        </p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
        {/* Left Column: Upload & Preview (5 cols) */}
        <div className="lg:col-span-5 space-y-4">
          <div
            onDragOver={(e) => e.preventDefault()}
            onDrop={handleDrop}
            className={`border-2 border-dashed rounded-3xl p-8 text-center transition-all flex flex-col items-center justify-center min-h-[300px] ${
              previewUrl
                ? 'border-emerald-500/40 bg-slate-900/60'
                : 'border-slate-700 hover:border-emerald-500/50 bg-slate-900/40'
            }`}
          >
            {previewUrl ? (
              <div className="space-y-4 w-full flex flex-col items-center">
                <div className="relative group max-w-xs overflow-hidden rounded-2xl border border-slate-700 shadow-xl">
                  <img
                    src={previewUrl}
                    alt="Upload Preview"
                    className="max-h-64 object-contain rounded-xl"
                  />
                </div>
                <div className="text-xs text-slate-400 truncate max-w-xs">
                  {selectedFile?.name} ({(selectedFile?.size / 1024).toFixed(1)} KB)
                </div>
              </div>
            ) : (
              <div className="space-y-4">
                <div className="w-16 h-16 rounded-2xl bg-emerald-500/10 border border-emerald-500/20 flex items-center justify-center mx-auto text-emerald-400">
                  <Upload className="w-8 h-8" />
                </div>
                <div>
                  <h3 className="text-base font-semibold text-white">Drag & drop your image here</h3>
                  <p className="text-xs text-slate-400 mt-1">Supports JPG, PNG, WEBP, or BMP</p>
                </div>
              </div>
            )}

            <div className="mt-5 flex items-center gap-3">
              <label className="cursor-pointer px-4 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-xs font-medium text-slate-200 transition-colors border border-slate-700">
                <span>{previewUrl ? 'Change Image' : 'Browse File'}</span>
                <input
                  type="file"
                  accept="image/*"
                  onChange={handleFileChange}
                  className="hidden"
                />
              </label>

              {previewUrl && (
                <button
                  onClick={handleReset}
                  className="p-2 rounded-xl bg-slate-800/80 hover:bg-slate-750 text-slate-400 hover:text-slate-200 border border-slate-700"
                  title="Clear image"
                >
                  <RotateCcw className="w-4 h-4" />
                </button>
              )}
            </div>
          </div>

          {/* Action button */}
          {previewUrl && !result && (
            <button
              onClick={handlePredict}
              disabled={loading}
              className="w-full py-3.5 rounded-2xl bg-gradient-to-r from-emerald-500 to-teal-500 hover:from-emerald-400 hover:to-teal-400 text-slate-950 font-bold text-sm shadow-lg shadow-emerald-500/20 transition-all flex items-center justify-center gap-2 disabled:opacity-50"
            >
              {loading ? (
                <>
                  <div className="w-4 h-4 border-2 border-slate-950 border-t-transparent rounded-full animate-spin" />
                  <span>Classifying Waste Image...</span>
                </>
              ) : (
                <>
                  <Sparkles className="w-4 h-4" />
                  <span>Run Model Prediction</span>
                </>
              )}
            </button>
          )}

          {error && (
            <div className="p-3.5 rounded-xl bg-red-500/10 border border-red-500/20 text-xs text-red-400 flex items-center gap-2">
              <AlertTriangle className="w-4 h-4 shrink-0" />
              <span>{error}</span>
            </div>
          )}
        </div>

        {/* Right Column: Prediction Results Card (7 cols) */}
        <div className="lg:col-span-7">
          {result ? (
            <div className="space-y-6 p-7 rounded-3xl bg-slate-900 border border-emerald-500/30 shadow-2xl">
              {/* Header result banner */}
              <div className="flex items-start justify-between">
                <div className="flex items-center gap-4">
                  <div className="text-5xl p-3 rounded-2xl bg-slate-800/80 border border-slate-700">
                    {result.icon}
                  </div>
                  <div>
                    <div className="flex items-center gap-2">
                      <span className="text-xs uppercase font-semibold text-slate-400 tracking-wider">
                        Classified As
                      </span>
                      <span
                        className={`text-[10px] font-bold px-2 py-0.5 rounded-full ${
                          result.is_recyclable
                            ? 'bg-emerald-500/10 text-emerald-400 border border-emerald-500/20'
                            : 'bg-red-500/10 text-red-400 border border-red-500/20'
                        }`}
                      >
                        {result.is_recyclable ? '♻️ Recyclable' : '🚫 Non-Recyclable'}
                      </span>
                    </div>
                    <h2 className="text-2xl sm:text-3xl font-extrabold text-white mt-1">
                      {result.predicted_class}
                    </h2>
                  </div>
                </div>

                <div className="text-right">
                  <span className="text-xs text-slate-400 block">Confidence</span>
                  <span className="text-2xl font-extrabold text-emerald-400">
                    {result.confidence}%
                  </span>
                </div>
              </div>

              {/* Confidence Meter Bar */}
              <div className="space-y-1.5 pt-2">
                <div className="w-full h-3 rounded-full bg-slate-800 overflow-hidden">
                  <div
                    className="h-full bg-gradient-to-r from-teal-400 to-emerald-400 rounded-full transition-all duration-700"
                    style={{ width: `${result.confidence}%` }}
                  />
                </div>
                <div className="flex justify-between text-[11px] text-slate-400">
                  <span>Engine: {result.engine}</span>
                  <span className="font-semibold text-slate-300">
                    {result.confidence >= 90 ? 'High Confidence' : 'Moderate Confidence'}
                  </span>
                </div>
              </div>

              {/* Actionable Disposal Guide */}
              <div className="p-4 rounded-2xl bg-slate-850 border border-slate-800 space-y-2">
                <h3 className="text-xs font-bold text-emerald-400 uppercase tracking-wider flex items-center gap-1.5">
                  <CheckCircle2 className="w-4 h-4" />
                  Recommended Disposal Bin & Action
                </h3>
                <p className="text-sm font-semibold text-white">{result.bin}</p>
                <p className="text-xs text-slate-300 leading-relaxed">{result.instructions}</p>
              </div>

              {/* Environmental Impact Notice */}
              <div className="p-3.5 rounded-xl bg-blue-500/10 border border-blue-500/20 text-xs text-blue-300">
                🌍 <strong>Eco Impact:</strong> {result.environmental_impact}
              </div>

              {/* Top-5 Predictions Breakdown */}
              <div className="space-y-3 pt-2">
                <h4 className="text-xs font-bold text-slate-300 uppercase tracking-wider">
                  Top 5 Prediction Probabilities
                </h4>
                <div className="space-y-2">
                  {result.top_probabilities?.map((item, idx) => (
                    <div key={idx} className="space-y-1 text-xs">
                      <div className="flex justify-between text-slate-300">
                        <span className="flex items-center gap-1.5 font-medium">
                          <span>{item.icon}</span>
                          <span>{item.class}</span>
                        </span>
                        <span className="font-mono text-emerald-400">{item.confidence}%</span>
                      </div>
                      <div className="w-full h-1.5 rounded-full bg-slate-800 overflow-hidden">
                        <div
                          className="h-full bg-emerald-500 rounded-full"
                          style={{ width: `${item.confidence}%` }}
                        />
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              {/* Action Buttons */}
              <div className="pt-4 border-t border-slate-800 flex items-center justify-between">
                <div className="text-[11px] text-slate-400">
                  Resolution: {result.image_info?.width} × {result.image_info?.height}
                </div>
                <button
                  onClick={downloadCSV}
                  className="flex items-center gap-1.5 px-4 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-xs font-semibold text-white border border-slate-700 transition-colors"
                >
                  <Download className="w-3.5 h-3.5 text-emerald-400" />
                  <span>Download Prediction Report (CSV)</span>
                </button>
              </div>
            </div>
          ) : (
            <div className="h-full min-h-[360px] border border-slate-800 rounded-3xl p-8 flex flex-col items-center justify-center text-center bg-slate-900/30">
              <div className="w-16 h-16 rounded-2xl bg-slate-800/80 flex items-center justify-center text-slate-500 mb-4">
                <Sparkles className="w-8 h-8" />
              </div>
              <h3 className="text-base font-bold text-white">No Image Classified Yet</h3>
              <p className="text-xs text-slate-400 max-w-sm mt-1 leading-relaxed">
                Choose or drop a photo on the left. The model will instantly extract features, detect
                the recyclable category, and provide disposal steps.
              </p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}


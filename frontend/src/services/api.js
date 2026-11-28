/**
 * RecycleVision Frontend API Service
 */

const API_BASE_URL = '/api';

export async function fetchHealth() {
  try {
    const res = await fetch(`${API_BASE_URL}/health`);
    if (!res.ok) throw new Error('Health check failed');
    return await res.json();
  } catch (err) {
    console.warn('API health check error:', err);
    return { status: 'offline', model_available: false };
  }
}

export async function fetchCategories() {
  const res = await fetch(`${API_BASE_URL}/categories`);
  if (!res.ok) throw new Error('Failed to fetch categories');
  return await res.json();
}

export async function fetchBestModelMetrics() {
  const res = await fetch(`${API_BASE_URL}/metrics/best-model`);
  if (!res.ok) throw new Error('Failed to fetch best model metrics');
  return await res.json();
}

export async function fetchModelRanking() {
  const res = await fetch(`${API_BASE_URL}/metrics/ranking`);
  if (!res.ok) throw new Error('Failed to fetch model ranking');
  return await res.json();
}

export async function fetchModelComparison() {
  const res = await fetch(`${API_BASE_URL}/metrics/comparison`);
  if (!res.ok) throw new Error('Failed to fetch model comparison');
  return await res.json();
}

export async function fetchPerClassAccuracy() {
  const res = await fetch(`${API_BASE_URL}/metrics/per-class`);
  if (!res.ok) throw new Error('Failed to fetch per-class accuracy');
  return await res.json();
}

export async function fetchConfidenceSummary() {
  const res = await fetch(`${API_BASE_URL}/metrics/confidence`);
  if (!res.ok) throw new Error('Failed to fetch confidence summary');
  return await res.json();
}

export async function fetchFolderPredictions(page = 1, pageSize = 25, category = 'all', status = 'all', search = '') {
  const params = new URLSearchParams({
    page: page.toString(),
    page_size: pageSize.toString(),
  });
  if (category && category !== 'all') params.append('category', category);
  if (status && status !== 'all') params.append('status', status);
  if (search) params.append('search', search);

  const res = await fetch(`${API_BASE_URL}/predictions/folder?${params.toString()}`);
  if (!res.ok) throw new Error('Failed to fetch folder predictions');
  return await res.json();
}

export async function predictSingleImage(file) {
  const formData = new FormData();
  formData.append('file', file);

  const res = await fetch(`${API_BASE_URL}/predict/single`, {
    method: 'POST',
    body: formData,
  });
  if (!res.ok) throw new Error('Prediction failed');
  return await res.json();
}

export async function predictBatchImages(files) {
  const formData = new FormData();
  for (const file of files) {
    formData.append('files', file);
  }

  const res = await fetch(`${API_BASE_URL}/predict/batch`, {
    method: 'POST',
    body: formData,
  });
  if (!res.ok) throw new Error('Batch prediction failed');
  return await res.json();
}

export async function fetchProjectInfo() {
  const res = await fetch(`${API_BASE_URL}/project-info`);
  if (!res.ok) throw new Error('Failed to fetch project info');
  return await res.json();
}

export async function fetchMunicipalities() {
  const res = await fetch(`${API_BASE_URL}/municipalities`);
  if (!res.ok) throw new Error('Failed to fetch municipalities');
  return await res.json();
}

export async function fetchCollectors(wasteType = '') {
  const url = wasteType
    ? `${API_BASE_URL}/collectors?waste_type=${encodeURIComponent(wasteType)}`
    : `${API_BASE_URL}/collectors`;
  const res = await fetch(url);
  if (!res.ok) throw new Error('Failed to fetch collectors');
  return await res.json();
}

export async function submitPickupRequest(formData) {
  const res = await fetch(`${API_BASE_URL}/pickup-requests`, {
    method: 'POST',
    body: formData,
  });
  if (!res.ok) throw new Error('Failed to submit pickup request');
  return await res.json();
}

export async function fetchPickupRequests() {
  const res = await fetch(`${API_BASE_URL}/pickup-requests`);
  if (!res.ok) throw new Error('Failed to fetch pickup requests');
  return await res.json();
}


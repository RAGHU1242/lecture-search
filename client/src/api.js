import axios from 'axios';

const api = axios.create({
  baseURL: import.meta.env.VITE_API_URL || '/api',
  timeout: 300_000, // indexing a long lecture can take a while
});

// FastAPI sends errors as { detail: "..." } (or a list for validation errors).
export function errorMessage(err) {
  const detail = err.response?.data?.detail;
  if (typeof detail === 'string') return detail;
  if (Array.isArray(detail)) return detail[0]?.msg || 'Invalid input';
  if (err.code === 'ECONNABORTED') return 'This is taking too long. Try a shorter lecture.';
  return 'Could not reach the server';
}

// 125 -> "2:05", 3725 -> "1:02:05"
export function formatTime(seconds) {
  const total = Math.floor(seconds);
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = String(total % 60).padStart(2, '0');
  return h ? `${h}:${String(m).padStart(2, '0')}:${s}` : `${m}:${s}`;
}

export default api;

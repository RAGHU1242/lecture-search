import { useEffect, useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import api, { errorMessage, formatTime } from '../api';
import { getVideoDuration } from '../components/YouTubePlayer';

const STEPS = ['Fetching the transcript', 'Splitting it into timed chunks', 'Creating embeddings', 'Saving to the vector store'];

const SAMPLES = [
  { label: 'MIT: Algorithms and Computation', url: 'https://www.youtube.com/watch?v=ZA-tUyM_y7s' },
];

export default function Home() {
  const navigate = useNavigate();
  const [url, setUrl] = useState('');
  const [lectures, setLectures] = useState([]);
  const [busy, setBusy] = useState(false);
  const [step, setStep] = useState(0);
  const [error, setError] = useState('');

  useEffect(() => {
    api.get('/lectures').then((res) => setLectures(res.data.lectures)).catch(() => {});
  }, []);

  // Cycle the progress text while the server works (it's one request, so this is an estimate).
  useEffect(() => {
    if (!busy) return;
    setStep(0);
    const timer = setInterval(() => setStep((s) => Math.min(s + 1, STEPS.length - 1)), 4000);
    return () => clearInterval(timer);
  }, [busy]);

  async function addLecture(link) {
    setError('');
    setBusy(true);
    try {
      const duration = await getVideoDuration(link); // the AI transcription needs it
      const res = await api.post('/lectures', { url: link, duration });
      navigate(`/lecture/${res.data.lecture.id}`);
    } catch (err) {
      setError(errorMessage(err));
      setBusy(false);
    }
  }

  return (
    <div className="space-y-10">
      <section className="mx-auto max-w-2xl text-center">
        <h1 className="text-3xl font-bold tracking-tight text-slate-900 sm:text-4xl">Stop scrubbing through lectures.</h1>
        <p className="mt-3 text-slate-600">
          Paste a YouTube lecture, ask a question, and jump straight to the moment it's explained.
        </p>

        <form
          onSubmit={(e) => { e.preventDefault(); addLecture(url); }}
          className="mt-6 flex flex-col gap-2 sm:flex-row"
        >
          <input className="input" placeholder="https://www.youtube.com/watch?v=..." value={url}
            onChange={(e) => setUrl(e.target.value)} disabled={busy} required />
          <button className="btn whitespace-nowrap" disabled={busy}>{busy ? 'Indexing...' : 'Add lecture'}</button>
        </form>

        {busy && (
          <div className="mt-4 rounded-lg bg-sky-50 p-3 text-left text-sm text-sky-900">
            {STEPS.map((s, i) => (
              <p key={s} className={i <= step ? '' : 'text-sky-300'}>{i < step ? '✓' : i === step ? '…' : '○'} {s}</p>
            ))}
            <p className="mt-1 text-xs text-sky-700">A 45-minute lecture usually takes 30 seconds to 2 minutes.</p>
          </div>
        )}
        {error && <p className="mt-3 text-sm text-red-600">{error}</p>}

        {!busy && (
          <p className="mt-3 text-sm text-slate-500">
            Try one:{' '}
            {SAMPLES.map((s) => (
              <button key={s.url} onClick={() => addLecture(s.url)} className="text-sky-700 underline hover:text-sky-900">{s.label}</button>
            ))}
          </p>
        )}
      </section>

      <section>
        <h2 className="mb-3 font-semibold text-slate-800">Indexed lectures</h2>
        {lectures.length === 0 ? (
          <p className="text-sm text-slate-500">None yet. Add one above.</p>
        ) : (
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
            {lectures.map((l) => (
              <Link key={l.id} to={`/lecture/${l.id}`} className="card overflow-hidden p-0 hover:border-sky-400">
                <img src={`https://i.ytimg.com/vi/${l.id}/mqdefault.jpg`} alt="" className="aspect-video w-full object-cover" />
                <div className="p-3">
                  <p className="line-clamp-2 font-medium text-slate-900">{l.title}</p>
                  <p className="mt-1 text-xs text-slate-500">{l.channel} · {formatTime(l.duration)} · {l.chunkCount} chunks</p>
                </div>
              </Link>
            ))}
          </div>
        )}
      </section>
    </div>
  );
}

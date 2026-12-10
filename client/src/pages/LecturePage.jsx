import { useEffect, useMemo, useRef, useState } from 'react';
import { Link, useNavigate, useParams } from 'react-router-dom';
import api, { errorMessage, formatTime } from '../api';
import YouTubePlayer from '../components/YouTubePlayer';

const EXAMPLES = ['What is this lecture about?', 'Summarize the key points', 'What examples are used?'];

// Turn "text [S1] more [S2][S3]" into text + clickable timestamp chips.
function AnswerText({ text, sources, onJump }) {
  const parts = text.split(/(\[S\d+\])/g);
  return (
    <p className="leading-relaxed text-slate-800">
      {parts.map((part, i) => {
        const match = part.match(/^\[S(\d+)\]$/);
        const source = match && sources[Number(match[1]) - 1];
        if (!source) return <span key={i}>{part}</span>;
        return (
          <button key={i} onClick={() => onJump(source.start)} className="chip" title="Jump to this moment">
            ▶ {formatTime(source.start)}
          </button>
        );
      })}
    </p>
  );
}

export default function LecturePage() {
  const { id } = useParams();
  const navigate = useNavigate();
  const player = useRef(null);
  const transcriptBox = useRef(null);

  const [lecture, setLecture] = useState(null);
  const [error, setError] = useState('');
  const [now, setNow] = useState(0);
  const [question, setQuestion] = useState('');
  const [thread, setThread] = useState([]); // [{ question, answer, sources, cited, covered }]
  const [asking, setAsking] = useState(false);

  useEffect(() => {
    api.get(`/lectures/${id}`)
      .then((res) => setLecture(res.data.lecture))
      .catch((err) => setError(errorMessage(err)));
  }, [id]);

  // Which transcript line is playing right now (last line that started before `now`).
  const activeIndex = useMemo(() => {
    if (!lecture) return -1;
    let idx = -1;
    for (let i = 0; i < lecture.segments.length && lecture.segments[i].start <= now; i++) idx = i;
    return idx;
  }, [lecture, now]);

  // Keep the active transcript line visible.
  useEffect(() => {
    const el = transcriptBox.current?.querySelector(`[data-i="${activeIndex}"]`);
    el?.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
  }, [activeIndex]);

  function jump(seconds) {
    player.current?.seekTo(seconds);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  }

  async function ask(q) {
    const text = (q ?? question).trim();
    if (text.length < 3) return;
    setAsking(true);
    setQuestion('');
    try {
      const res = await api.post(`/lectures/${id}/ask`, { question: text });
      setThread((t) => [{ question: text, ...res.data }, ...t]);
    } catch (err) {
      setThread((t) => [{ question: text, answer: errorMessage(err), sources: [], cited: [], covered: false, failed: true }, ...t]);
    } finally {
      setAsking(false);
    }
  }

  async function remove() {
    if (!confirm('Remove this lecture from the library?')) return;
    await api.delete(`/lectures/${id}`);
    navigate('/');
  }

  if (error) return <p className="text-red-600">{error} · <Link to="/" className="underline">Back</Link></p>;
  if (!lecture) return <p className="text-slate-500">Loading...</p>;

  return (
    <div className="grid gap-6 lg:grid-cols-[3fr_2fr]">
      {/* Left: video + live transcript */}
      <div className="space-y-4 lg:sticky lg:top-4 lg:self-start">
        <YouTubePlayer ref={player} videoId={lecture.id} onTime={setNow} />
        <div>
          <h1 className="text-xl font-bold text-slate-900">{lecture.title}</h1>
          <p className="text-sm text-slate-500">
            {lecture.channel} · {formatTime(lecture.duration)} · {lecture.chunkCount} searchable chunks ·{' '}
            {lecture.transcriptSource === 'youtube-captions' ? 'YouTube captions' : 'AI transcription'} ·{' '}
            <button onClick={remove} className="text-red-500 hover:underline">remove</button>
          </p>
        </div>
        <div ref={transcriptBox} className="card h-56 overflow-y-auto p-3 text-sm">
          {lecture.segments.map((s, i) => (
            <button key={i} data-i={i} onClick={() => jump(s.start)}
              className={`block w-full rounded px-2 py-1 text-left hover:bg-slate-100 ${i === activeIndex ? 'bg-sky-100 text-sky-900' : 'text-slate-600'}`}>
              <span className="mr-2 font-mono text-xs text-slate-400">{formatTime(s.start)}</span>{s.text}
            </button>
          ))}
        </div>
      </div>

      {/* Right: ask + answers */}
      <div className="space-y-4">
        <form onSubmit={(e) => { e.preventDefault(); ask(); }} className="card space-y-3">
          <label className="block font-semibold text-slate-800">Ask this lecture</label>
          <div className="flex gap-2">
            <input className="input" placeholder="e.g. Where does he define an algorithm?" value={question}
              onChange={(e) => setQuestion(e.target.value)} maxLength={500} disabled={asking} />
            <button className="btn" disabled={asking || question.trim().length < 3}>{asking ? '...' : 'Ask'}</button>
          </div>
          {thread.length === 0 && (
            <div className="flex flex-wrap gap-2">
              {EXAMPLES.map((e) => (
                <button type="button" key={e} onClick={() => ask(e)} disabled={asking}
                  className="rounded-full border border-slate-300 px-3 py-1 text-xs text-slate-600 hover:border-sky-400 hover:text-sky-700">
                  {e}
                </button>
              ))}
            </div>
          )}
        </form>

        {asking && <div className="card animate-pulse text-sm text-slate-500">Searching the lecture...</div>}

        {thread.map((item, n) => (
          <div key={thread.length - n} className="card space-y-3">
            <p className="text-sm font-semibold text-slate-900">Q: {item.question}</p>
            {item.covered ? (
              <AnswerText text={item.answer} sources={item.sources} onJump={jump} />
            ) : (
              <p className={item.failed ? 'text-red-600' : 'text-amber-700'}>{item.answer}</p>
            )}
            {item.sources?.length > 0 && (
              <details className="text-sm" open={n === 0}>
                <summary className="cursor-pointer text-slate-500">Sources from the lecture ({item.sources.length})</summary>
                <ul className="mt-2 space-y-2">
                  {item.sources.map((s, i) => (
                    <li key={i}>
                      <button onClick={() => jump(s.start)}
                        className={`w-full rounded-lg border p-2 text-left hover:border-sky-400 ${item.cited.includes(i + 1) ? 'border-sky-300 bg-sky-50' : 'border-slate-200'}`}>
                        <span className="font-mono text-xs font-semibold text-sky-700">S{i + 1} · {formatTime(s.start)}–{formatTime(s.end)}</span>
                        <span className="ml-2 text-xs text-slate-400">similarity {s.score.toFixed(2)}</span>
                        <span className="mt-1 line-clamp-2 block text-slate-600">{s.text}</span>
                      </button>
                    </li>
                  ))}
                </ul>
              </details>
            )}
          </div>
        ))}
      </div>
    </div>
  );
}

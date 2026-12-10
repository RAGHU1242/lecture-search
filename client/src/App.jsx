import { Link, Navigate, Route, Routes } from 'react-router-dom';
import Home from './pages/Home';
import LecturePage from './pages/LecturePage';

export default function App() {
  return (
    <>
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto flex max-w-6xl items-center justify-between px-4 py-3">
          <Link to="/" className="flex items-center gap-2 text-lg font-bold text-slate-900">
            <span className="grid h-7 w-7 place-items-center rounded-md bg-sky-600 text-sm text-white">▶</span>
            Lecture Search
          </Link>
          <span className="hidden text-sm text-slate-500 sm:block">Ask a lecture. Jump to the answer.</span>
        </div>
      </header>
      <main className="mx-auto max-w-6xl px-4 py-8">
        <Routes>
          <Route path="/" element={<Home />} />
          <Route path="/lecture/:id" element={<LecturePage />} />
          <Route path="*" element={<Navigate to="/" />} />
        </Routes>
      </main>
    </>
  );
}

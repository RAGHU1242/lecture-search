import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    port: 5173,
    // In development, calls to /api go to the FastAPI server on port 8000.
    proxy: { '/api': process.env.API_PROXY || 'http://localhost:8000' },
  },
});

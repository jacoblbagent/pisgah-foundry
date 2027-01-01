import { defineConfig } from 'vite';

export default defineConfig({
  base: './',
  server: { host: '127.0.0.1', port: 5186, strictPort: true },
  preview: { host: '127.0.0.1', port: 5186, strictPort: true },
  build: { target: 'es2020', outDir: 'docs', emptyOutDir: true, chunkSizeWarningLimit: 2500 },
});

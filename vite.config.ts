import { execSync } from 'node:child_process';
import { defineConfig } from 'vitest/config';

let rev = 'dev';
try { rev = execSync('git rev-parse --short HEAD', { stdio: ['ignore', 'pipe', 'ignore'] }).toString().trim(); } catch { /* コミット前 */ }

export default defineConfig({
  base: './',
  define: { __BUILD__: JSON.stringify(`${process.env.npm_package_version ?? '1.0.0'}+${rev}`) },
  worker: { format: 'es' },
  build: { target: 'es2022', chunkSizeWarningLimit: 1600 },
  test: { include: ['tests/**/*.test.ts'], testTimeout: 60000 },
});

// インストール済みの Chromium をそのまま使い、WebGPU を有効にして起動する
import { existsSync, readdirSync } from 'node:fs';
import { homedir } from 'node:os';
import { join } from 'node:path';
import { chromium } from 'playwright';
function find() {
  if (process.env.CHROME_PATH) return process.env.CHROME_PATH;
  if (existsSync(chromium.executablePath())) return chromium.executablePath();
  const root = join(homedir(), 'Library/Caches/ms-playwright');
  for (const d of existsSync(root) ? readdirSync(root).filter((n) => /^chromium-\d+$/.test(n)).sort().reverse() : []) {
    const p = join(root, d, 'chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing');
    if (existsSync(p)) return p;
  }
  return undefined;
}
export const launch = (extra = []) => chromium.launch({ executablePath: find(), args: ['--headless=new', '--enable-unsafe-webgpu', '--enable-gpu', '--use-angle=metal', '--ignore-gpu-blocklist', ...extra] });

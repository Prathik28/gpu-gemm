// Runs every shader in headless Chrome and fails on any wrong result. No npm packages needed (Node 22+).
// Usage: node test/run.mjs        CHROME=/path/to/chrome overrides the browser; SOFTWARE=1 forces a software GPU.
import { spawn } from 'node:child_process';
import { createServer } from 'node:http';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, dirname, basename } from 'node:path';
import { fileURLToPath } from 'node:url';

const SIZES = [64, 128, 256];
const WEBGPU = ['naive', 'block4x4', 'tiled', 'int8', 'int8_block'];
const web = join(dirname(fileURLToPath(import.meta.url)), '..', 'web');
const chrome = process.env.CHROME || (process.platform === 'darwin'
  ? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome' : 'google-chrome');

const server = createServer((req, res) => {
  const name = basename(req.url.split('?')[0]) || 'index.html';
  try {
    const body = readFileSync(join(web, name));
    res.writeHead(200, { 'content-type': name.endsWith('.js') ? 'text/javascript' : 'text/html' });
    res.end(body);
  } catch { res.writeHead(404); res.end(); }
});
await new Promise((ok) => server.listen(0, '127.0.0.1', ok));

const profile = mkdtempSync(join(tmpdir(), 'gemm-'));
const flags = ['--headless=new', '--remote-debugging-port=0', `--user-data-dir=${profile}`, '--no-first-run',
  '--enable-unsafe-webgpu', '--ignore-gpu-blocklist'];
if (process.env.SOFTWARE) flags.push('--no-sandbox', '--use-angle=swiftshader', '--use-webgpu-adapter=swiftshader',
  '--enable-unsafe-swiftshader', '--enable-features=Vulkan');
const browser = spawn(chrome, [...flags, 'about:blank'], { stdio: ['ignore', 'ignore', 'pipe'] });

let code = 1;
const timer = setTimeout(() => { console.error('timed out'); browser.kill(); process.exit(1); }, 240000);
try {
  const port = await new Promise((ok, fail) => {
    browser.stderr.on('data', (d) => { const m = /ws:\/\/127\.0\.0\.1:(\d+)\//.exec(d); if (m) ok(m[1]); });
    browser.on('exit', () => fail(new Error('Chrome exited early')));
    browser.on('error', fail);
  });
  const url = `http://127.0.0.1:${server.address().port}/index.html`;
  const page = await (await fetch(`http://127.0.0.1:${port}/json/new?${url}`, { method: 'PUT' })).json();
  const ws = new WebSocket(page.webSocketDebuggerUrl);
  await new Promise((ok, fail) => { ws.onopen = ok; ws.onerror = fail; });
  let id = 0;
  const evaluate = (expression) => new Promise((ok, fail) => {
    const mine = ++id;
    const listen = (e) => {
      const m = JSON.parse(e.data);
      if (m.id !== mine) return;
      ws.removeEventListener('message', listen);
      if (m.error || m.result.exceptionDetails) fail(new Error(JSON.stringify(m.error || m.result.exceptionDetails)));
      else ok(m.result.result.value);
    };
    ws.addEventListener('message', listen);
    ws.send(JSON.stringify({ id: mine, method: 'Runtime.evaluate', params: { expression, awaitPromise: true, returnByValue: true } }));
  });

  for (let i = 0; i < 100 && !(await evaluate("document.readyState === 'complete' && typeof window.run === 'function'")); i++)
    await new Promise((ok) => setTimeout(ok, 100));
  const out = await evaluate(`window.run(${JSON.stringify(SIZES)})`);
  if (out.error) throw new Error(out.error);

  console.log(`adapter: ${out.adapter}`);
  const failures = [];
  for (const n of SIZES) {
    for (const kernel of [...WEBGPU, 'glsl_webgl2']) {
      const row = out.results.find((r) => r.n === n && r.kernel === kernel);
      const limit = kernel.startsWith('int8') ? 0 : 1e-3;
      // A missing row or a NaN check must count as a failure.
      const pass = row !== undefined && row.check !== null && row.check <= limit;
      console.log(`${pass ? 'ok  ' : 'FAIL'} n=${n} ${kernel} check=${row ? row.check : 'missing'}`);
      if (!pass) failures.push(`${kernel}@${n}`);
    }
  }
  code = failures.length ? 1 : 0;
  console.log(failures.length ? `failed: ${failures.join(', ')}` : 'all shaders passed');
  ws.close();
} catch (e) {
  console.error(e.message);
} finally {
  clearTimeout(timer);
  browser.kill();
  server.close();
  setTimeout(() => { rmSync(profile, { recursive: true, force: true }); process.exit(code); }, 500);
}

// WebGPU matrix multiply: float32 (naive, 4x4 register block, tiled) and INT8 (packed, int32 result).
const head = (type) => `
struct P { n : u32 }
@group(0) @binding(0) var<storage, read> A : array<${type[0]}>;
@group(0) @binding(1) var<storage, read> B : array<${type[1]}>;
@group(0) @binding(2) var<storage, read_write> C : array<${type[2]}>;
@group(0) @binding(3) var<uniform> p : P;`;
const F = ['f32', 'f32', 'f32'];

const SHADERS = {
  // One invocation per output element.
  naive: head(F) + `
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) g : vec3u) {
  let n = p.n;
  var s = 0.0;
  for (var k = 0u; k < n; k++) { s += A[g.y * n + k] * B[k * n + g.x]; }
  C[g.y * n + g.x] = s;
}`,

  // One invocation computes a 4x4 patch; B is read four values at a time.
  block4x4: head(['f32', 'vec4f', 'vec4f']) + `
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) g : vec3u) {
  let n = p.n; let q = n / 4u; let i = g.y * 4u;
  var c0 = vec4f(); var c1 = vec4f(); var c2 = vec4f(); var c3 = vec4f();
  for (var k = 0u; k < n; k++) {
    let b = B[k * q + g.x];
    c0 += A[i * n + k] * b;
    c1 += A[(i + 1u) * n + k] * b;
    c2 += A[(i + 2u) * n + k] * b;
    c3 += A[(i + 3u) * n + k] * b;
  }
  C[i * q + g.x] = c0; C[(i + 1u) * q + g.x] = c1; C[(i + 2u) * q + g.x] = c2; C[(i + 3u) * q + g.x] = c3;
}`,

  // 32x32 tiles staged in workgroup memory (8 KB of the 16 KB default limit), plus the 4x4 patch.
  tiled: head(['f32', 'vec4f', 'vec4f']) + `
var<workgroup> As : array<f32, 1024>;
var<workgroup> Bs : array<vec4f, 256>;
@compute @workgroup_size(8, 8)
fn main(@builtin(workgroup_id) w : vec3u, @builtin(local_invocation_id) l : vec3u,
        @builtin(local_invocation_index) li : u32) {
  let n = p.n; let q = n / 4u; let row = w.y * 32u; let col = w.x * 8u;
  var c0 = vec4f(); var c1 = vec4f(); var c2 = vec4f(); var c3 = vec4f();
  for (var k0 = 0u; k0 < n; k0 += 32u) {
    for (var e = li; e < 1024u; e += 64u) { As[e] = A[(row + e / 32u) * n + k0 + e % 32u]; }
    for (var e = li; e < 256u; e += 64u) { Bs[e] = B[(k0 + e / 8u) * q + col + e % 8u]; }
    workgroupBarrier();
    let r = l.y * 4u * 32u;
    for (var k = 0u; k < 32u; k++) {
      let b = Bs[k * 8u + l.x];
      c0 += As[r + k] * b;
      c1 += As[r + 32u + k] * b;
      c2 += As[r + 64u + k] * b;
      c3 += As[r + 96u + k] * b;
    }
    workgroupBarrier();
  }
  let o = (row + l.y * 4u) * q + col + l.x;
  C[o] = c0; C[o + q] = c1; C[o + 2u * q] = c2; C[o + 3u * q] = c3;
}`,

  // INT8: four values per u32. A is packed along rows, B along columns, so both run along k.
  int8: head(['u32', 'u32', 'i32']) + `
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) g : vec3u) {
  let n = p.n; let q = n / 4u;
  var s = 0;
  for (var k = 0u; k < q; k++) {
    let a = unpack4xI8(A[g.y * q + k]);
    let b = unpack4xI8(B[g.x * q + k]);
    s += dot(a, b);
  }
  C[g.y * n + g.x] = s;
}`,

  // INT8 with the same idea as block4x4: one invocation computes a 4x4 patch of C.
  int8_block: head(['u32', 'u32', 'vec4i']) + `
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) g : vec3u) {
  let n = p.n; let q = n / 4u; let i = g.y * 4u; let j = g.x * 4u;
  var c0 = vec4i(); var c1 = vec4i(); var c2 = vec4i(); var c3 = vec4i();
  for (var k = 0u; k < q; k++) {
    let a0 = unpack4xI8(A[i * q + k]);        let a1 = unpack4xI8(A[(i + 1u) * q + k]);
    let a2 = unpack4xI8(A[(i + 2u) * q + k]); let a3 = unpack4xI8(A[(i + 3u) * q + k]);
    let b0 = unpack4xI8(B[j * q + k]);        let b1 = unpack4xI8(B[(j + 1u) * q + k]);
    let b2 = unpack4xI8(B[(j + 2u) * q + k]); let b3 = unpack4xI8(B[(j + 3u) * q + k]);
    c0 += vec4i(dot(a0, b0), dot(a0, b1), dot(a0, b2), dot(a0, b3));
    c1 += vec4i(dot(a1, b0), dot(a1, b1), dot(a1, b2), dot(a1, b3));
    c2 += vec4i(dot(a2, b0), dot(a2, b1), dot(a2, b2), dot(a2, b3));
    c3 += vec4i(dot(a3, b0), dot(a3, b1), dot(a3, b2), dot(a3, b3));
  }
  C[i * q + g.x] = c0; C[(i + 1u) * q + g.x] = c1; C[(i + 2u) * q + g.x] = c2; C[(i + 3u) * q + g.x] = c3;
}`,
};

// Output elements covered by one workgroup, per side.
const SPAN = { naive: 8, block4x4: 32, tiled: 32, int8: 8, int8_block: 32 };

function rng(seed) {
  return () => {
    seed = (seed + 0x6D2B79F5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function makeInputs(n) {
  const r = rng(42);
  const a = new Float32Array(n * n), b = new Float32Array(n * n);
  const ai = new Int8Array(n * n), bi = new Int8Array(n * n), biT = new Int8Array(n * n);
  for (let i = 0; i < n * n; i++) {
    a[i] = r() * 2 - 1; b[i] = r() * 2 - 1;
    ai[i] = Math.floor(r() * 255) - 127; bi[i] = Math.floor(r() * 255) - 127;
  }
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) biT[j * n + i] = bi[i * n + j];
  return { a, b, ai, bi, biT };
}

// Recompute random elements on the CPU. Float: worst relative error. INT8: number of mismatches.
function verify(name, inp, c, n) {
  const r = rng(7);
  let worst = 0;
  // Small matrices are checked in full; larger ones by sampling.
  const all = n <= 128;
  for (let s = 0; s < (all ? n * n : 300); s++) {
    const i = all ? Math.floor(s / n) : Math.floor(r() * n), j = all ? s % n : Math.floor(r() * n);
    let ref = 0;
    if (name.startsWith('int8')) {
      for (let k = 0; k < n; k++) ref += inp.ai[i * n + k] * inp.bi[k * n + j];
      if (c[i * n + j] !== ref) worst += 1;
    } else {
      for (let k = 0; k < n; k++) ref += inp.a[i * n + k] * inp.b[k * n + j];
      worst = Math.max(worst, Math.abs(c[i * n + j] - ref) / Math.max(1, Math.abs(ref)));
    }
  }
  return worst;
}

// Single-threaded i-k-j baseline in JavaScript.
function cpuMultiply(a, b, n) {
  const c = new Float32Array(n * n);
  for (let i = 0; i < n; i++)
    for (let k = 0; k < n; k++) {
      const v = a[i * n + k];
      for (let j = 0; j < n; j++) c[i * n + j] += v * b[k * n + j];
    }
  return c;
}

async function runKernel(device, timed, name, n, inp) {
  const S = GPUBufferUsage;
  const bytes = n * n * 4;
  const upload = (data) => {
    const buf = device.createBuffer({ size: data.byteLength, usage: S.STORAGE | S.COPY_DST });
    device.queue.writeBuffer(buf, 0, data);
    return buf;
  };
  const A = upload(name.startsWith('int8') ? inp.ai : inp.a);
  const B = upload(name.startsWith('int8') ? inp.biT : inp.b);
  const C = device.createBuffer({ size: bytes, usage: S.STORAGE | S.COPY_SRC });
  const U = device.createBuffer({ size: 16, usage: S.UNIFORM | S.COPY_DST });
  device.queue.writeBuffer(U, 0, new Uint32Array([n, 0, 0, 0]));
  const read = device.createBuffer({ size: bytes, usage: S.MAP_READ | S.COPY_DST });

  const module = device.createShaderModule({ code: SHADERS[name] });
  const pipeline = await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' } });
  const bind = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [A, B, C, U].map((buffer, binding) => ({ binding, resource: { buffer } })),
  });

  let qs, qbuf, qread;
  if (timed) {
    qs = device.createQuerySet({ type: 'timestamp', count: 2 });
    qbuf = device.createBuffer({ size: 16, usage: S.QUERY_RESOLVE | S.COPY_SRC });
    qread = device.createBuffer({ size: 16, usage: S.MAP_READ | S.COPY_DST });
  }

  const times = [];
  for (let run = 0; run < 6; run++) {
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass(timed
      ? { timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } } : {});
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bind);
    const groups = Math.ceil(n / SPAN[name]);
    pass.dispatchWorkgroups(groups, groups);
    pass.end();
    if (timed) { enc.resolveQuerySet(qs, 0, 2, qbuf, 0); enc.copyBufferToBuffer(qbuf, 0, qread, 0, 16); }
    const t0 = performance.now();
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();
    let ms = performance.now() - t0;
    if (timed) {
      await qread.mapAsync(GPUMapMode.READ);
      const t = new BigUint64Array(qread.getMappedRange());
      const gpu = Number(t[1] - t[0]) / 1e6;
      if (gpu > 0) ms = gpu;
      qread.unmap();
    }
    if (run > 0) times.push(ms);   // first run is warm-up
  }

  const enc = device.createCommandEncoder();
  enc.copyBufferToBuffer(C, 0, read, 0, bytes);
  device.queue.submit([enc.finish()]);
  await read.mapAsync(GPUMapMode.READ);
  const copy = read.getMappedRange().slice(0);
  const out = name.startsWith('int8') ? new Int32Array(copy) : new Float32Array(copy);
  read.unmap();
  [A, B, C, U, read].forEach((x) => x.destroy());
  times.sort((x, y) => x - y);
  return { ms: times[Math.floor(times.length / 2)], out };
}

async function benchmark(sizes, log) {
  if (!navigator.gpu) throw new Error('WebGPU is not available in this browser.');
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new Error('No GPU adapter found.');
  const timed = adapter.features.has('timestamp-query');
  const device = await adapter.requestDevice({
    requiredFeatures: timed ? ['timestamp-query'] : [],
    requiredLimits: {
      maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
      maxBufferSize: adapter.limits.maxBufferSize,
    },
  });
  const info = adapter.info || {};
  const rows = { adapter: `${info.vendor || '?'} ${info.architecture || ''}`.trim(), timer: timed ? 'timestamp-query' : 'wall clock', results: [] };
  const add = (n, kernel, ms, check) => {
    const row = { n, kernel, ms: +ms.toFixed(2), gops: +((2 * n * n * n) / (ms * 1e6)).toFixed(1), check };
    rows.results.push(row);
    log(row);
  };
  for (const n of sizes) {
    const inp = makeInputs(n);
    if (n <= 1024) {
      const t0 = performance.now();
      const c = cpuMultiply(inp.a, inp.b, n);
      add(n, 'cpu_js', performance.now() - t0, verify('cpu', inp, c, n));
    }
    for (const name of Object.keys(SHADERS)) {
      const { ms, out } = await runKernel(device, timed, name, n, inp);
      add(n, name, ms, verify(name, inp, out, n));
    }
  }
  return rows;
}

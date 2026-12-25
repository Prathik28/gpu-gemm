// The same multiply as a GLSL ES 3.00 fragment shader (WebGL2): each output pixel is one element of C.
const VERT = `#version 300 es
void main() {
  // One triangle that covers the whole viewport.
  gl_Position = vec4(vec2((gl_VertexID << 1) & 2, gl_VertexID & 2) * 2.0 - 1.0, 0.0, 1.0);
}`;

const FRAG = `#version 300 es
precision highp float;
precision highp sampler2D;
uniform sampler2D A, B;
uniform int n;
out vec4 color;
void main() {
  int i = int(gl_FragCoord.y), j = int(gl_FragCoord.x);
  float s = 0.0;
  for (int k = 0; k < n; k++) {
    s += texelFetch(A, ivec2(k, i), 0).r * texelFetch(B, ivec2(j, k), 0).r;
  }
  color = vec4(s, 0.0, 0.0, 1.0);
}`;

function benchmarkGLSL(sizes) {
  const gl = document.createElement('canvas').getContext('webgl2', { powerPreference: 'high-performance' });
  if (!gl || !gl.getExtension('EXT_color_buffer_float')) return [];
  const shader = (type, source) => {
    const s = gl.createShader(type);
    gl.shaderSource(s, source);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    return s;
  };
  const program = gl.createProgram();
  gl.attachShader(program, shader(gl.VERTEX_SHADER, VERT));
  gl.attachShader(program, shader(gl.FRAGMENT_SHADER, FRAG));
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
  gl.useProgram(program);

  const texture = (unit, n, data) => {
    const t = gl.createTexture();
    gl.activeTexture(gl.TEXTURE0 + unit);
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.R32F, n, n);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    if (data) gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, n, n, gl.RED, gl.FLOAT, data);
    return t;
  };

  const rows = [];
  // Larger sizes risk the browser's GPU watchdog, since one draw does all the work.
  for (const n of sizes.filter((s) => s <= 1024)) {
    const inp = makeInputs(n);
    const a = texture(0, n, inp.a), b = texture(1, n, inp.b), c = texture(2, n);
    const fb = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, c, 0);
    gl.uniform1i(gl.getUniformLocation(program, 'A'), 0);
    gl.uniform1i(gl.getUniformLocation(program, 'B'), 1);
    gl.uniform1i(gl.getUniformLocation(program, 'n'), n);
    gl.viewport(0, 0, n, n);

    const pixel = new Float32Array(4);
    const times = [];
    for (let run = 0; run < 6; run++) {
      const t0 = performance.now();
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.FLOAT, pixel);   // waits for the GPU
      if (run > 0) times.push(performance.now() - t0);
    }
    const all = new Float32Array(n * n * 4);
    gl.readPixels(0, 0, n, n, gl.RGBA, gl.FLOAT, all);
    const out = new Float32Array(n * n);
    for (let e = 0; e < n * n; e++) out[e] = all[e * 4];
    times.sort((x, y) => x - y);
    const ms = times[2];
    rows.push({ n, kernel: 'glsl_webgl2', ms: +ms.toFixed(2), gops: +((2 * n * n * n) / (ms * 1e6)).toFixed(1), check: verify('glsl', inp, out, n) });
    gl.deleteFramebuffer(fb);
    [a, b, c].forEach((t) => gl.deleteTexture(t));
  }
  return rows;
}

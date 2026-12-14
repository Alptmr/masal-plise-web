/* Fenstererkennung mit KI
 * 1) DeepLabV3+ MobileNetV2, trainiert auf ADE20K (Apache-2.0, TensorFlow Models) findet, wo im Foto Fenster/Glas ist.
 * 2) Das Fenster wird entzerrt; Rahmen- und Sprossenstreben (zwei parallele Kanten mit einfarbiger Fläche dazwischen)
 *    zerlegen es rekursiv in Glasscheiben.
 * 3) Mehrere Durchläufe + die klassischen Detektoren liefern Kandidaten; jede Scheibe wird bewertet
 *    (Rahmenband außen einfarbig, Glas innen, KI-Glasanteil) und die beste überlappungsfreie Auswahl gewinnt.
 */
(function () {
 'use strict';
 const OUT = new Set([2, 3, 5, 7, 10, 12, 14, 17, 21, 26, 30, 35, 47, 49, 53, 62, 69, 73, 80, 81, 84, 87, 92, 95, 105, 128, 137, 140]); // Außen: Gebäude, Himmel, Baum, Straße …
 const WIN = 9; // ADE20K "windowpane"
 let ortP = null, sessP = null;
 function loadOrt() {
  if (!ortP) ortP = new Promise((res, rej) => {
   if (window.ort) return res(window.ort);
   const s = document.createElement('script'); s.src = 'vendor/ort/ort.wasm.min.js';
   s.onload = () => { const o = window.ort; o.env.wasm.wasmPaths = new URL('vendor/ort/', location.href).href; o.env.wasm.numThreads = 1; res(o); };
   s.onerror = () => { ortP = null; rej(new Error('ort')); }; document.head.appendChild(s);
  });
  return ortP;
 }
 function session() {
  // Modell als .onnx laden; wo nur Textdateien ausgeliefert werden, als Base64-Text
  const model = async () => { for (const f of ['fenster-ade20k.onnx']) try { const r = await fetch('vendor/ort/' + f); if (r.ok) { const u = new Uint8Array(await r.arrayBuffer()); if (u.length > 1e6) return u; } } catch (e) { /* weiter */ }
   const t = (await (await fetch('vendor/ort/fenster-ade20k.onnx.b64.txt')).text()).trim(), b = atob(t), u = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i); return u; };
  if (!sessP) sessP = Promise.all([loadOrt(), model()]).then(([o, m]) => o.InferenceSession.create(m, {executionProviders: ['wasm']})).catch(e => { sessP = null; throw e; });
  return sessP;
 }
 // Segmentierung: Klassen-Index je Pixel (W×H)
 async function segment(px, W, H) {
  const sess = await session(), o = window.ort;
  const k = 513 / Math.max(W, H), w = Math.round(W * k), h = Math.round(H * k);
  const c = document.createElement('canvas'); c.width = w; c.height = h;
  const src = document.createElement('canvas'); src.width = W; src.height = H; src.getContext('2d').putImageData(new ImageData(px, W, H), 0, 0);
  const g = c.getContext('2d', {willReadFrequently: true}); g.imageSmoothingQuality = 'high'; g.drawImage(src, 0, 0, w, h);
  const d = g.getImageData(0, 0, w, h).data, inp = new Uint8Array(513 * 513 * 3);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const i = (y * w + x) * 4, j = (y * 513 + x) * 3; inp[j] = d[i]; inp[j + 1] = d[i + 1]; inp[j + 2] = d[i + 2]; }
  const r = await sess.run({ImageTensor: new o.Tensor('uint8', inp, [1, 513, 513, 3])});
  const lab = r[Object.keys(r)[0]].data, s = new Uint8Array(W * H);
  for (let y = 0; y < H; y++) { const sy = Math.min(h - 1, Math.floor(y * k)); for (let x = 0; x < W; x++) s[y * W + x] = Number(lab[sy * 513 + Math.min(w - 1, Math.floor(x * k))]); }
  return s;
 }
 // Glasmaske: Fensterklasse + Außenansicht, nur Komponenten mit genug "Fenster"
 function glassMask(s, W, H) {
  const N = W * H, G = new Uint8Array(N), win = new Uint8Array(N);
  for (let i = 0; i < N; i++) { win[i] = s[i] === WIN ? 1 : 0; G[i] = win[i] || OUT.has(s[i]) ? 1 : 0; }
  const r = Math.max(1, Math.floor(Math.max(3, Math.floor(Math.min(H, W) * .025)) / 2));
  // Box-Dilatation (separabel)
  const t = new Uint8Array(N), Gd = new Uint8Array(N), ps = new Int32Array(Math.max(W, H) + 1);
  for (let y = 0; y < H; y++) { for (let x = 0; x < W; x++) ps[x + 1] = ps[x] + G[y * W + x]; for (let x = 0; x < W; x++) t[y * W + x] = ps[Math.min(W, x + r + 1)] - ps[Math.max(0, x - r)] > 0 ? 1 : 0; }
  for (let x = 0; x < W; x++) { for (let y = 0; y < H; y++) ps[y + 1] = ps[y] + t[y * W + x]; for (let y = 0; y < H; y++) Gd[y * W + x] = ps[Math.min(H, y + r + 1)] - ps[Math.max(0, y - r)] > 0 ? 1 : 0; }
  const lab = new Int32Array(N), st = new Int32Array(N), keep = new Uint8Array(N); let n = 0;
  for (let s0 = 0; s0 < N; s0++) {
   if (!Gd[s0] || lab[s0]) continue; n++; let sp = 0; st[sp++] = s0; lab[s0] = n; const mem = []; let wa = 0, ga = 0;
   while (sp) { const p = st[--sp]; mem.push(p); wa += win[p]; ga += G[p]; const x = p % W;
    if (x > 0 && Gd[p - 1] && !lab[p - 1]) { lab[p - 1] = n; st[sp++] = p - 1; }
    if (x < W - 1 && Gd[p + 1] && !lab[p + 1]) { lab[p + 1] = n; st[sp++] = p + 1; }
    if (p >= W && Gd[p - W] && !lab[p - W]) { lab[p - W] = n; st[sp++] = p - W; }
    if (p < N - W && Gd[p + W] && !lab[p + W]) { lab[p + W] = n; st[sp++] = p + W; } }
   if (wa > .12 * ga && wa > N * .005) for (const p of mem) if (G[p]) keep[p] = 1;
  }
  return keep;
 }
 // 3×3-Homographie
 function homog(src, dst) {
  const A = [], b = [];
  for (let i = 0; i < 4; i++) { const [x, y] = src[i], [u, v] = dst[i]; A.push([x, y, 1, 0, 0, 0, -u * x, -u * y]); b.push(u); A.push([0, 0, 0, x, y, 1, -v * x, -v * y]); b.push(v); }
  const n = 8; for (let c = 0; c < n; c++) { let m = c; for (let r = c + 1; r < n; r++) if (Math.abs(A[r][c]) > Math.abs(A[m][c])) m = r; [A[c], A[m]] = [A[m], A[c]]; [b[c], b[m]] = [b[m], b[c]]; for (let r = 0; r < n; r++) { if (r === c) continue; const f = A[r][c] / A[c][c]; for (let k = c; k < n; k++) A[r][k] -= f * A[c][k]; b[r] -= f * b[c]; } }
  const h = b.map((v, i) => v / A[i][i]); return [h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], 1];
 }
 const apply = (M, [x, y]) => { const w = M[6] * x + M[7] * y + M[8]; return [(M[0] * x + M[1] * y + M[2]) / w, (M[3] * x + M[4] * y + M[5]) / w]; };
 // Bild per Homographie entzerren (Rückwärtsabbildung, nächster Nachbar)
 function warp(Minv, srcArr, W, H, ch, RW, RH) {
  const out = new Uint8Array(RW * RH * ch);
  for (let y = 0; y < RH; y++) for (let x = 0; x < RW; x++) {
   const [sx, sy] = apply(Minv, [x + .5, y + .5]), xi = Math.floor(sx), yi = Math.floor(sy);
   if (xi < 0 || yi < 0 || xi >= W || yi >= H) continue; const si = (yi * W + xi) * ch, di = (y * RW + x) * ch;
   for (let c = 0; c < ch; c++) out[di + c] = srcArr[si + c];
  }
  return out;
 }
 function cannyMask(cv, rgb, RW, RH, lo, hi, blur) {
  const m = new cv.Mat(RH, RW, cv.CV_8UC1), d = m.data;
  for (let i = 0, n = RW * RH; i < n; i++) d[i] = Math.round(.299 * rgb[i * 3] + .587 * rgb[i * 3 + 1] + .114 * rgb[i * 3 + 2]);
  cv.GaussianBlur(m, m, new cv.Size(blur, blur), 0); const e = new cv.Mat(); cv.Canny(m, e, lo, hi);
  const E = new Uint8Array(e.data); m.delete(); e.delete(); for (let i = 0; i < E.length; i++) E[i] = E[i] ? 1 : 0; return E;
 }
 // Kantenkonsistenz entlang einer Achse (±1 px Toleranz) im Rechteck
 function profile(E, RW, x0, y0, x1, y1, vert) {
  if (vert) { const c = new Float32Array(x1 - x0); for (let x = x0; x < x1; x++) { let s = 0; for (let y = y0; y < y1; y++) { const i = y * RW + x; if (E[i] || (x > 0 && E[i - 1]) || (x < RW - 1 && E[i + 1])) s++; } c[x - x0] = s / Math.max(1, y1 - y0); } return c; }
  const c = new Float32Array(y1 - y0); for (let y = y0; y < y1; y++) { let s = 0; for (let x = x0; x < x1; x++) { const i = y * RW + x; if (E[i] || (y > 0 && E[i - RW]) || E[i + RW]) s++; } c[y - y0] = s / Math.max(1, x1 - x0); } return c;
 }
 function splits(c, L, thr) {
  const pk = []; for (let i = 1; i < c.length - 1; i++) if (c[i] >= thr && c[i] >= c[i - 1] && c[i] >= c[i + 1]) pk.push(i);
  const m = []; for (const p of pk) { if (m.length && p - m[m.length - 1] <= 2) { if (c[p] > c[m[m.length - 1]]) m[m.length - 1] = p; } else m.push(p); }
  const bars = [], used = new Set(), mn = Math.max(2, Math.floor(L * .004)), mx = Math.floor(L * .16);
  for (let i = 0; i < m.length; i++) { const a = m[i]; if (used.has(a)) continue; for (let j = i + 1; j < m.length; j++) { const b = m[j]; if (b - a < mn) continue; if (b - a > mx) break; bars.push([a, b, c[a] + c[b]]); used.add(a); used.add(b); break; } }
  for (const a of m) if (!used.has(a) && c[a] >= .8) bars.push([a, a, 2 * c[a]]);
  return bars;
 }
 // Anteil der Pixel nahe am Median (einfarbig?) + Außenanteil
 function uniform(R, O, RW, x0, y0, x1, y1) {
  const r = [], g = [], b = []; let o = 0, n = 0;
  const step = Math.max(1, Math.floor(Math.sqrt((x1 - x0) * (y1 - y0) / 3000)));
  for (let y = y0; y < y1; y += step) for (let x = x0; x < x1; x += step) { const i = y * RW + x; r.push(R[i * 3]); g.push(R[i * 3 + 1]); b.push(R[i * 3 + 2]); o += O[i]; n++; }
  if (!n) return [0, 1];
  const med = a => { const s = a.slice().sort((p, q) => p - q); return s[s.length >> 1]; }, mr = med(r), mg = med(g), mb = med(b);
  let u = 0; for (let i = 0; i < n; i++) if (Math.max(Math.abs(r[i] - mr), Math.abs(g[i] - mg), Math.abs(b[i] - mb)) < 28) u++;
  return [u / n, o / n];
 }
 function xycut(C, x0, y0, x1, y1, thr, depth, out) {
  const w = x1 - x0, h = y1 - y0; let best = null;
  for (const vert of [true, false]) {
   const c = profile(C.E, C.RW, x0, y0, x1, y1, vert), L = vert ? w : h, LL = vert ? C.RW : C.RH;
   const bs = splits(c, L, thr).filter(b => b[0] > LL * .08 && b[1] < L - LL * .08), good = [];
   for (const [a, b, sc] of bs) {
    if (b - a < 2) { if (sc >= 1.7) good.push([a, b, sc]); continue; }
    const [uf, of] = vert ? uniform(C.R, C.O, C.RW, x0 + a + 1, y0, x0 + b, y1) : uniform(C.R, C.O, C.RW, x0, y0 + a + 1, x1, y0 + b);
    if (uf > .75 && of < .3) good.push([a, b, sc + uf]);
   }
   if (good.length) { const sc = Math.max(...good.map(b => b[2])); if (!best || sc > best[0]) best = [sc, vert, good]; }
  }
  if (!best || depth > 6) { out.push([x0, y0, x1, y1]); return out; }
  const [, vert, bs] = best; bs.sort((p, q) => p[0] - q[0]);
  const L = vert ? w : h, ed = [[0, 0], ...bs.map(b => [b[0], b[1]]), [L, L]];
  for (let i = 0; i + 1 < ed.length; i++) {
   const b0 = ed[i][1], a1 = ed[i + 1][0]; if (a1 - b0 < (vert ? C.RW : C.RH) * .06) continue;
   if (vert) xycut(C, x0 + b0, y0, x0 + a1, y1, thr, depth + 1, out); else xycut(C, x0, y0 + b0, x1, y0 + a1, thr, depth + 1, out);
  }
  return out;
 }
 // Zellränder nach innen bis zur Glaskante ziehen
 function refine(C, [a, b, c_, d]) {
  const res = [a, b, c_, d];
  for (let side = 0; side < 4; side++) {
   const vert = side === 0 || side === 2, L = vert ? c_ - a : d - b;
   const c = vert ? profile(C.E, C.RW, a, b + Math.floor((d - b) * .1), c_, d - Math.floor((d - b) * .1), true) : profile(C.E, C.RW, a + Math.floor((c_ - a) * .1), b, c_ - Math.floor((c_ - a) * .1), d, false);
   const idx = []; if (side < 2) for (let i = 0; i < Math.floor(L * .3); i++) idx.push(i); else for (let i = L - 1; i > Math.floor(L * .7); i--) idx.push(i);
   let last = null, prev = null;
   for (const i of idx) {
    if (c[i] < .55) continue;
    if (prev !== null) { const lo = Math.min(prev, i), hi = Math.max(prev, i); if (hi - lo > 2) { const [uf, of] = vert ? uniform(C.R, C.O, C.RW, a + lo + 1, b, a + hi, d) : uniform(C.R, C.O, C.RW, a, b + lo + 1, c_, b + hi); if (uf < .7 || of > .3) break; } }
    last = i; prev = i;
   }
   if (last !== null) res[side] = (vert ? a : b) + last;
  }
  return res;
 }
 // Fensterviereck aus der Glasmaske (Extrempunkte), Seiten an lange Kanten anlegen
 function outerQuad(K, W, H) {
  let tl = null, tr = null, br = null, bl = null, mn = 1e9, mxs = -1e9, mxd = -1e9, mnd = 1e9;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { if (!K[y * W + x]) continue; const s = x + y, df = x - y; if (s < mn) { mn = s; tl = [x, y]; } if (s > mxs) { mxs = s; br = [x, y]; } if (df > mxd) { mxd = df; tr = [x, y]; } if (df < mnd) { mnd = df; bl = [x, y]; } }
  return tl ? [tl, tr, br, bl] : null;
 }
 function snapSides(Q, segs, W, H) {
  const sides = [];
  for (let i = 0; i < 4; i++) {
   const A = Q[i], B = Q[(i + 1) % 4], dx = B[0] - A[0], dy = B[1] - A[1], ln = Math.hypot(dx, dy), u = [dx / ln, dy / ln], nr = [-u[1], u[0]];
   const cand = [];
   for (const [x1, y1, x2, y2] of segs) {
    const vx = x2 - x1, vy = y2 - y1, lv = Math.hypot(vx, vy); if (Math.abs((vx * u[0] + vy * u[1]) / lv) < Math.cos(8 * Math.PI / 180)) continue;
    const mx = (x1 + x2) / 2 - A[0], my = (y1 + y2) / 2 - A[1], off = mx * nr[0] + my * nr[1], t = mx * u[0] + my * u[1];
    if (Math.abs(off) > Math.max(H, W) * .07 || t < -.05 * ln || t > 1.05 * ln) continue; cand.push([off, lv, x1, y1, x2, y2]);
   }
   let line = [A, u];
   if (cand.length) {
    cand.sort((p, q) => p[0] - q[0]); const groups = [];
    for (const c of cand) { const g = groups[groups.length - 1]; if (g && c[0] - g[g.length - 1][0] < Math.max(H, W) * .006) g.push(c); else groups.push([c]); }
    const g = groups.reduce((p, q) => q.reduce((s, x) => s + x[1], 0) > p.reduce((s, x) => s + x[1], 0) ? q : p);
    if (g.reduce((s, x) => s + x[1], 0) > ln * .3) {
     const pts = []; for (const x of g) pts.push([x[2], x[3]], [x[4], x[5]]);
     const cx = pts.reduce((s, p) => s + p[0], 0) / pts.length, cy = pts.reduce((s, p) => s + p[1], 0) / pts.length;
     let sxx = 0, sxy = 0, syy = 0; for (const [x, y] of pts) { sxx += (x - cx) ** 2; sxy += (x - cx) * (y - cy); syy += (y - cy) ** 2; }
     const th = .5 * Math.atan2(2 * sxy, sxx - syy); line = [[cx, cy], [Math.cos(th), Math.sin(th)]];
    }
   }
   sides.push(line);
  }
  const isect = ([p, r], [q, t]) => { const det = r[0] * -t[1] - (-t[0]) * r[1]; if (Math.abs(det) < 1e-9) return null; const qx = q[0] - p[0], qy = q[1] - p[1], a = (qx * -t[1] - (-t[0]) * qy) / det; return [p[0] + a * r[0], p[1] + a * r[1]]; };
  const Qn = []; for (let i = 0; i < 4; i++) Qn.push(isect(sides[(i + 3) % 4], sides[i]));
  if (Qn.some(p => !p) || !convex(Qn)) return Q;
  return Math.abs(area(Qn) / area(Q) - 1) < .6 ? Qn : Q;
 }
 const area = q => Math.abs(q.reduce((s, p, i) => { const n = q[(i + 1) % 4]; return s + p[0] * n[1] - n[0] * p[1]; }, 0)) / 2;
 const convex = q => { let sg = 0; for (let i = 0; i < 4; i++) { const a = q[i], b = q[(i + 1) % 4], c = q[(i + 2) % 4], z = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]); if (Math.abs(z) < 1e-6) return false; const s = Math.sign(z); if (sg && s !== sg) return false; sg = s; } return true; };
 // Fluchtpunkte der Rahmenstreben -> Entzerrung, die Sprossen exakt waagrecht/senkrecht macht
 function eig3min(M) { // kleinster Eigenvektor einer symmetrischen 3×3-Matrix (Jacobi)
  const A = M.map(r => r.slice()), V = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  for (let it = 0; it < 50; it++) {
   let p = 0, q = 1; for (const [i, j] of [[0, 1], [0, 2], [1, 2]]) if (Math.abs(A[i][j]) > Math.abs(A[p][q])) { p = i; q = j; }
   if (Math.abs(A[p][q]) < 1e-12) break;
   const th = .5 * Math.atan2(2 * A[p][q], A[q][q] - A[p][p]), c = Math.cos(th), s = Math.sin(th);
   for (let k = 0; k < 3; k++) { const a = A[k][p], b = A[k][q]; A[k][p] = c * a - s * b; A[k][q] = s * a + c * b; }
   for (let k = 0; k < 3; k++) { const a = A[p][k], b = A[q][k]; A[p][k] = c * a - s * b; A[q][k] = s * a + c * b; }
   for (let k = 0; k < 3; k++) { const a = V[k][p], b = V[k][q]; V[k][p] = c * a - s * b; V[k][q] = s * a + c * b; }
  }
  let m = 0; for (let i = 1; i < 3; i++) if (A[i][i] < A[m][m]) m = i; return [V[0][m], V[1][m], V[2][m]];
 }
 const inv3 = m => { const [a, b, c, d, e, f, g, h, i] = m, A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g, D = -(b * i - c * h), E = a * i - c * g, F = -(a * h - b * g), G = b * f - c * e, Hh = -(a * f - c * d), Ii = a * e - b * d, det = a * A + b * B + c * C; return [A / det, D / det, G / det, B / det, E / det, Hh / det, C / det, F / det, Ii / det]; };
 function vpSetup(I) {
  const {W, H, K, segs} = I; let x0 = W, y0 = H, x1 = 0, y1 = 0;
  for (let i = 0; i < W * H; i++) if (K[i]) { const x = i % W, y = (i / W) | 0; if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
  if (x1 <= x0) return null;
  const mx = (x1 - x0) * .08, my = (y1 - y0) * .08, cx = (x0 + x1) / 2, cy = (y0 + y1) / 2, sc = Math.max(x1 - x0, y1 - y0) / 2;
  const S = new Int32Array((W + 1) * (H + 1)); for (let y = 0; y < H; y++) { let r = 0; for (let x = 0; x < W; x++) { r += K[y * W + x]; S[(y + 1) * (W + 1) + x + 1] = S[y * (W + 1) + x + 1] + r; } }
  const near = (x, y) => { const R = Math.max(4, Math.round(Math.min(W, H) * .02)), a = Math.max(0, Math.round(x) - R), b = Math.max(0, Math.round(y) - R), c = Math.min(W, Math.round(x) + R), d = Math.min(H, Math.round(y) + R); if (c <= a || d <= b) return false; const n = S[d * (W + 1) + c] - S[b * (W + 1) + c] - S[d * (W + 1) + a] + S[b * (W + 1) + a]; return n > .15 * (c - a) * (d - b); };
  const vs = [], hs = [];
  for (const [ax, ay, bx, by] of segs) {
   if (!near((ax + bx) / 2, (ay + by) / 2) || !near(ax * .8 + bx * .2, ay * .8 + by * .2) || !near(ax * .2 + bx * .8, ay * .2 + by * .8)) continue;
   if (Math.min(ax, bx) < x0 - mx || Math.max(ax, bx) > x1 + mx || Math.min(ay, by) < y0 - my || Math.max(ay, by) > y1 + my) continue;
   const dx = bx - ax, dy = by - ay, len = Math.hypot(dx, dy), a = Math.abs(Math.atan2(dy, dx));
   const p = [(ax - cx) / sc, (ay - cy) / sc, 1], q = [(bx - cx) / sc, (by - cy) / sc, 1];
   const l = [p[1] - q[1], q[0] - p[0], p[0] * q[1] - p[1] * q[0]], n = Math.hypot(l[0], l[1]); const L = [l[0] / n, l[1] / n, l[2] / n, len];
   if (Math.abs(a - Math.PI / 2) < .25) vs.push(L); else if (a < .32 || a > Math.PI - .32) hs.push(L);
  }
  const vp = Ls => { if (Ls.length < 3) return null; let use = Ls, v;
   for (let it = 0; it < 3; it++) { const M = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]; for (const l of use) for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) M[i][j] += l[3] * l[i] * l[j]; v = eig3min(M);
    const res = use.map(l => Math.abs(l[0] * v[0] + l[1] * v[1] + l[2] * v[2]) / Math.hypot(v[0], v[1], v[2] * 1)); const sorted = res.slice().sort((p, q) => p - q), cut = sorted[Math.floor(sorted.length * .75)] * 2 + 1e-6; use = use.filter((l, i) => res[i] <= cut); if (use.length < 3) break; }
   return v; };
  const vv = vp(vs), vh = vp(hs); if (!vv || !vh) return null;
  // H: vh -> (1,0,0), vv -> (0,1,0), Mittelpunkt -> (0,0,1)
  const B = [vh[0], vv[0], 0, vh[1], vv[1], 0, vh[2], vv[2], 1], Hm = inv3(B); if (!Hm.every(Number.isFinite)) return null;
  const f = (x, y) => { const X = (x - cx) / sc, Y = (y - cy) / sc, w = Hm[6] * X + Hm[7] * Y + Hm[8]; return [(Hm[0] * X + Hm[1] * Y + Hm[2]) / w, (Hm[3] * X + Hm[4] * Y + Hm[5]) / w, w]; };
  const us = [], ws = []; let neg = 0;
  for (let y = 0; y < H; y += 2) for (let x = 0; x < W; x += 2) if (K[y * W + x]) { const [u, v, w] = f(x, y); if (w <= 0) neg++; us.push(u); ws.push(v); }
  if (neg > us.length * .02) return null;
  const pc = (a, t) => { const s2 = a.slice().sort((p, q) => p - q); return s2[Math.min(s2.length - 1, Math.floor(s2.length * t))]; };
  return {Hi: inv3(Hm), cx, cy, sc, u0: pc(us, .01), u1: pc(us, .99), v0: pc(ws, .01), v1: pc(ws, .99)};
 }
 function vpQuad(I, exp) {
  const r = I.vpRect, du = (r.u1 - r.u0) * (exp - 1) / 2, dv = (r.v1 - r.v0) * (exp - 1) / 2, Hi = r.Hi;
  const back = (u, v) => { const w = Hi[6] * u + Hi[7] * v + Hi[8]; return [((Hi[0] * u + Hi[1] * v + Hi[2]) / w) * r.sc + r.cx, ((Hi[3] * u + Hi[4] * v + Hi[5]) / w) * r.sc + r.cy]; };
  let Q = [back(r.u0 - du, r.v0 - dv), back(r.u1 + du, r.v0 - dv), back(r.u1 + du, r.v1 + dv), back(r.u0 - du, r.v1 + dv)];
  // Reihenfolge oben-links, oben-rechts, unten-rechts, unten-links sicherstellen
  const c = [Q.reduce((s, p) => s + p[0], 0) / 4, Q.reduce((s, p) => s + p[1], 0) / 4];
  Q.sort((p, q) => Math.atan2(p[1] - c[1], p[0] - c[0]) - Math.atan2(q[1] - c[1], q[0] - c[0]));
  let i0 = 0; for (let i = 1; i < 4; i++) if (Q[i][0] + Q[i][1] < Q[i0][0] + Q[i0][1]) i0 = i; Q = [0, 1, 2, 3].map(k => Q[(i0 + k) % 4]);
  if (!convex(Q) || Q.some(p => !Number.isFinite(p[0]))) return null;
  return Q.map(([x, y]) => [Math.min(I.W - 1, Math.max(0, x)), Math.min(I.H - 1, Math.max(0, y))]);
 }
 function runOnce(cv, I, exp, thrs) {
  const {W, H, K, rgb, O, segs} = I;
  let Q = I.vpRect ? vpQuad(I, exp) : null;
  if (!Q) {
   Q = outerQuad(K, W, H); if (!Q) return [];
   const cx = Q.reduce((s, p) => s + p[0], 0) / 4, cy = Q.reduce((s, p) => s + p[1], 0) / 4;
   Q = Q.map(([x, y]) => [cx + (x - cx) * exp, cy + (y - cy) * exp]);
   Q = snapSides(Q, segs, W, H).map(([x, y]) => [Math.min(W - 1, Math.max(0, x)), Math.min(H - 1, Math.max(0, y))]);
  }
  const d = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
  const qw = Math.max(d(Q[0], Q[1]), d(Q[3], Q[2])), qh = Math.max(d(Q[0], Q[3]), d(Q[1], Q[2])), sc = 500 / Math.max(qw, qh);
  const RW = Math.max(20, Math.floor(qw * sc)), RH = Math.max(20, Math.floor(qh * sc));
  const D = [[0, 0], [RW, 0], [RW, RH], [0, RH]], M = homog(Q, D), Mi = homog(D, Q);
  const R = warp(Mi, rgb, W, H, 3, RW, RH), RK = warp(Mi, K, W, H, 1, RW, RH), RO = warp(Mi, O, W, H, 1, RW, RH);
  const C = {RW, RH, R, O: RO, E: cannyMask(cv, R, RW, RH, 30, 90, 3)};
  const res = [];
  for (const thr of thrs) {
   for (let cell of xycut(C, 0, 0, RW, RH, thr, 0, [])) {
    const [a, b, c_, dd] = refine(C, cell);
    if (c_ - a < RW * .05 || dd - b < RH * .05) continue;
    let g = 0, n = 0; for (let y = b; y < dd; y += 2) for (let x = a; x < c_; x += 2) { g += RK[y * RW + x]; n++; }
    if (!n || g / n < .45) continue;
    res.push([[a, b], [c_, b], [c_, dd], [a, dd]].map(p => apply(Mi, p)));
   }
  }
  return res;
 }
 // Bewertung einer Scheibe im Arbeitsbild
 function score(I, q) {
  const {W, H, K, rgb} = I, cx = q.reduce((s, p) => s + p[0], 0) / 4, cy = q.reduce((s, p) => s + p[1], 0) / 4;
  const px = (x, y) => { x = Math.min(W - 1, Math.max(0, Math.round(x))); y = Math.min(H - 1, Math.max(0, Math.round(y))); const i = (y * W + x) * 3; return [rgb[i], rgb[i + 1], rgb[i + 2]]; };
  let us = 0, ds = 0;
  for (let s = 0; s < 4; s++) {
   const A = q[s], B = q[(s + 1) % 4], dx = B[0] - A[0], dy = B[1] - A[1], ln = Math.hypot(dx, dy) || 1; let n = [dy / ln, -dx / ln];
   if (((A[0] + B[0]) / 2 - cx) * n[0] + ((A[1] + B[1]) / 2 - cy) * n[1] < 0) n = [-n[0], -n[1]];
   const po = [], pi = [];
   for (let k = 0; k < 30; k++) { const t = .1 + .8 * k / 29, x = A[0] + dx * t, y = A[1] + dy * t; for (const o of [3, 5, 7]) po.push(px(x + n[0] * o * I.u, y + n[1] * o * I.u)); for (const o of [4, 7, 10]) pi.push(px(x - n[0] * o * I.u, y - n[1] * o * I.u)); }
   const med = j => { const a = po.map(p => p[j]).sort((p, q) => p - q); return a[a.length >> 1]; }, m = [med(0), med(1), med(2)];
   us += po.filter(p => Math.max(Math.abs(p[0] - m[0]), Math.abs(p[1] - m[1]), Math.abs(p[2] - m[2])) < 28).length / po.length;
   const mi = [0, 1, 2].map(j => pi.reduce((s, p) => s + p[j], 0) / pi.length); ds += Math.max(...mi.map((v, j) => Math.abs(v - m[j])));
  }
  const mask = qmask(q, W, H); let g = 0, a = 0; for (const i of mask) { g += K[i]; a++; }
  const gf = a ? g / a : 0;
  return {q, sc: us / 4 * Math.min(1, ds / 4 / 25) * gf, gf, mask: new Set(mask), a};
 }
 // Kandidaten aus Rahmenfarbe: Rahmen einfarbig maskieren, Löcher darin = Scheiben (exakt, auch schräg)
 function frameHoles(cv, I) {
  const {W, H, K, rgb, O} = I, N = W * H;
  let x0 = W, y0 = H, x1 = 0, y1 = 0; for (let i = 0; i < N; i++) if (K[i]) { const x = i % W, y = (i / W) | 0; if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
  if (x1 <= x0) return [];
  const mg = Math.floor(Math.min(W, H) * .04); x0 = Math.max(0, x0 - mg); y0 = Math.max(0, y0 - mg); x1 = Math.min(W, x1 + mg + 1); y1 = Math.min(H, y1 + mg + 1);
  // Lab
  const m = new cv.Mat(H, W, cv.CV_8UC3); m.data.set(rgb); const lab = new cv.Mat(); cv.cvtColor(m, lab, cv.COLOR_RGB2Lab); const L = new Float32Array(lab.data); m.delete(); lab.delete();
  // Farbmodi glatter Nicht-Außen-Pixel nahe Glas
  const hist = new Map();
  for (let y = y0 + 1; y < y1 - 1; y += 2) for (let x = x0 + 1; x < x1 - 1; x += 2) {
   const i = y * W + x; if (O[i]) continue; const gx = Math.abs(L[(i + 1) * 3] - L[(i - 1) * 3]), gy = Math.abs(L[(i + W) * 3] - L[(i - W) * 3]); if (gx + gy > 20) continue;
   const k = ((L[i * 3] / 12) | 0) * 10000 + ((L[i * 3 + 1] / 12) | 0) * 100 + ((L[i * 3 + 2] / 12) | 0); const e = hist.get(k) || [0, 0, 0, 0]; e[0]++; e[1] += L[i * 3]; e[2] += L[i * 3 + 1]; e[3] += L[i * 3 + 2]; hist.set(k, e);
  }
  // nur dunkle Rahmen (Anthrazit/Schwarz): bei weißen Rahmen ist heller Himmel nicht unterscheidbar
  const modes = [...hist.values()].sort((a, b) => b[0] - a[0]).slice(0, 3).map(e => [e[1] / e[0], e[2] / e[0], e[3] / e[0]]).filter(c => c[0] < 115);
  const out = [], RA = (x1 - x0) * (y1 - y0);
  for (const fc of modes) for (const T of [16, 24]) {
   const free = new cv.Mat(H, W, cv.CV_8UC1, new cv.Scalar(0)), fd = free.data;
   for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) { const i = y * W + x, d = Math.hypot(L[i * 3] - fc[0], L[i * 3 + 1] - fc[1], L[i * 3 + 2] - fc[2]); fd[i] = (d < T && !O[i]) ? 0 : 1; }
   const k5 = cv.Mat.ones(5, 5, cv.CV_8U); cv.morphologyEx(free, free, cv.MORPH_OPEN, k5); k5.delete();
   const F = new Uint8Array(free.data); free.delete();
   const lb = new Int32Array(N), st = new Int32Array(N); let n = 0;
   for (let s0 = 0; s0 < N; s0++) {
    if (!F[s0] || lb[s0]) continue; n++; let sp = 0; st[sp++] = s0; lb[s0] = n; let a = 0, g = 0, edge = false, mn = 1e9, mxs = -1e9, mxd = -1e9, mnd = 1e9, tl, tr, br, bl;
    while (sp) { const p = st[--sp], x = p % W, y = (p / W) | 0; a++; g += K[p];
     if ((x <= x0 && x0 > 0) || (y <= y0 && y0 > 0) || (x >= x1 - 1 && x1 < W) || (y >= y1 - 1 && y1 < H)) edge = true;
     const s = x + y, df = x - y; if (s < mn) { mn = s; tl = [x, y]; } if (s > mxs) { mxs = s; br = [x, y]; } if (df > mxd) { mxd = df; tr = [x, y]; } if (df < mnd) { mnd = df; bl = [x, y]; }
     for (const q of [x > 0 ? p - 1 : -1, x < W - 1 ? p + 1 : -1, p - W, p + W]) if (q >= 0 && q < N && F[q] && !lb[q]) { lb[q] = n; st[sp++] = q; } }
    if (edge || a < RA * .015 || g < .5 * a) continue;
    const Q = [tl, tr, br, bl]; if (!convex(Q)) continue; const fill = a / area(Q); if (fill < .9 || fill > 1.12) continue;
    Q.fill = fill; out.push(Q);
   }
  }
  return out;
 }
 function qmask(q, W, H) {
  const xs = q.map(p => p[0]), ys = q.map(p => p[1]), x0 = Math.max(0, Math.floor(Math.min(...xs))), x1 = Math.min(W - 1, Math.ceil(Math.max(...xs))), y0 = Math.max(0, Math.floor(Math.min(...ys))), y1 = Math.min(H - 1, Math.ceil(Math.max(...ys)));
  const out = [], sg = Math.sign(q.reduce((s, p, i) => { const n = q[(i + 1) % 4]; return s + p[0] * n[1] - n[0] * p[1]; }, 0)) || 1;
  for (let y = y0 + (y0 & 1); y <= y1; y += 2) for (let x = x0 + (x0 & 1); x <= x1; x += 2) { let ok = true; for (let i = 0; i < 4 && ok; i++) { const a = q[i], b = q[(i + 1) % 4]; if (sg * ((b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])) < 0) ok = false; } if (ok) out.push(y * W + x); }
  return out;
 }
 const inter = (a, b) => { let n = 0; const [s, l] = a.size < b.size ? [a, b] : [b, a]; for (const i of s) if (l.has(i)) n++; return n; };
 function select(cands) {
  const uniq = [];
  for (const c of cands.slice().sort((p, q) => q.sc - p.sc)) { if (uniq.some(u => { const i = inter(c.mask, u.mask); return i / (c.mask.size + u.mask.size - i) > .85; })) continue; uniq.push(c); }
  let keep = [];
  for (const c of uniq) {
   const inner = uniq.filter(u => u !== c && u.a < c.a * .8 && inter(u.mask, c.mask) > .85 * u.a && u.sc > Math.max(.15, .5 * c.sc));
   // enthält zwei getrennte gute Scheiben -> ist keine einzelne Scheibe
   if (inner.some((u, i) => inner.some((v, j) => j > i && inter(u.mask, v.mask) < .1 * Math.min(u.a, v.a)))) continue;
   keep.push(c);
  }
  const dims = q => { const d = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]); return [(d(q[0], q[1]) + d(q[3], q[2])) / 2, (d(q[0], q[3]) + d(q[1], q[2])) / 2]; };
  const ang = (a, b) => Math.atan2(b[1] - a[1], b[0] - a[0]), adiff = (x, y) => { let d = Math.abs(x - y) % Math.PI; return Math.min(d, Math.PI - d); };
  const regular = q => adiff(ang(q[0], q[1]), ang(q[3], q[2])) < .22 && adiff(ang(q[0], q[3]), ang(q[1], q[2])) < .26;
  keep = keep.filter(c => { const [w, h] = dims(c.q); return Math.min(w, h) / Math.max(w, h) > .12 && regular(c.q); });
  const sel = [];
  for (const c of keep.sort((p, q) => q.sc * q.a ** .3 - p.sc * p.a ** .3)) if (sel.every(o => inter(c.mask, o.mask) < .15 * Math.min(c.a, o.a))) sel.push(c);
  if (!sel.length) return sel;
  const amax = Math.max(...sel.map(c => c.a));
  // kleine Flügel (z. B. schmale Drehflügel) behalten, wenn sie eindeutig als Scheibe erkannt sind
  return sel.filter(c => c.a > .12 * amax || (c.a > .05 * amax && c.sc >= .75 && c.gf >= .9 && (([w, h]) => Math.min(w, h) / Math.max(w, h))(dims(c.q)) > .4));
 }
 // Scheiben einer Reihe teilen Ober-/Unterkante: zu kurz erkannte Scheiben (z. B. dunkles Auto hinter dem Glas) bis zur Linie der Nachbarn verlängern
 function alignRows(sel) {
  const top = q => [q[0], q[1]], bot = q => [q[3], q[2]], yAt = ([a, b], x) => a[1] + (b[1] - a[1]) * (x - a[0]) / ((b[0] - a[0]) || 1);
  const span = q => [Math.min(q[0][1], q[1][1]), Math.max(q[2][1], q[3][1])];
  const orig = sel.map(c => c.q.map(p => p.slice()));
  sel.forEach((c, i) => {
   const q = c.q, [t0, b0] = span(q), h = b0 - t0, w = Math.max(q[1][0], q[2][0]) - Math.min(q[0][0], q[3][0]);
   const nb = orig.filter((o, j) => { if (j === i) return false; const [t1, b1] = span(o), ov = Math.min(b0, b1) - Math.max(t0, t1);
    const gap = Math.max(Math.min(o[0][0], o[3][0]) - Math.max(q[1][0], q[2][0]), Math.min(q[0][0], q[3][0]) - Math.max(o[1][0], o[2][0]));
    return ov > .4 * Math.min(h, b1 - t1) && gap > -.1 * w && gap < .5 * w; });
   if (!nb.length) return;
   for (const [side, ia, ib, dir] of [[bot, 3, 2, 1], [top, 0, 1, -1]]) {
    const tg = [ia, ib].map(k => { const ys = nb.map(o => yAt(side(o), q[k][0])); return ys.reduce((s, v) => s + v, 0) / ys.length; });
    const d = tg.map((y, n) => (y - q[[ia, ib][n]][1]) * dir);
    if (!d.every(v => v > .06 * h && v < .7 * h)) continue;
    // keine Verlängerung in eine andere Scheibe hinein
    const xl = Math.min(q[0][0], q[3][0]), xr = Math.max(q[1][0], q[2][0]);
    const hit = orig.some((o, j) => { if (j === i) return false; const ol = Math.min(o[0][0], o[3][0]), or = Math.max(o[1][0], o[2][0]); if (Math.min(xr, or) - Math.max(xl, ol) < .2 * Math.min(xr - xl, or - ol)) return false;
     const [t1, b1] = span(o); return dir > 0 ? t1 > b0 - .2 * h && t1 < Math.max(...tg) + .02 * h : b1 < t0 + .2 * h && b1 > Math.min(...tg) - .02 * h; });
    if (!hit) { q[ia][1] = tg[0]; q[ib][1] = tg[1]; }
   }
  });
 }
 // Reihen vervollständigen: zwischen zwei Rahmenstreben einer Reihe liegt ohne Plissee meist ein übersehener Flügel
 function gridFill(src, sel, f, GW, GH, RS) {
  if (sel.length < 2) return;
  const k = Math.min(1, 900 / Math.max(src.width, src.height)), W = Math.round(src.width * k), H = Math.round(src.height * k);
  const c = document.createElement('canvas'); c.width = W; c.height = H; const g = c.getContext('2d', {willReadFrequently: true}); g.drawImage(src, 0, 0, W, H);
  const P = g.getImageData(0, 0, W, H).data, px = (x, y) => { const i = (Math.min(H - 1, Math.max(0, y | 0)) * W + Math.min(W - 1, Math.max(0, x | 0))) * 4; return [P[i], P[i + 1], P[i + 2]]; };
  const Q = sel.map(c => c.q.map(([x, y]) => [x * k, y * k]));
  // Rahmenfarbe: schmaler Ring direkt außerhalb der Scheiben
  const ring = [[], [], []];
  for (const q of Q) { const cx = q.reduce((s, p) => s + p[0], 0) / 4, cy = q.reduce((s, p) => s + p[1], 0) / 4;
   for (let e = 0; e < 4; e++) { const a = q[e], b = q[(e + 1) % 4]; for (let t = .2; t <= .8; t += .05) { const x = a[0] + (b[0] - a[0]) * t, y = a[1] + (b[1] - a[1]) * t, dx = x - cx, dy = y - cy, d = Math.hypot(dx, dy) || 1;
    for (const o of [5, 7]) { const v = px(x + dx / d * o, y + dy / d * o); for (let j = 0; j < 3; j++) ring[j].push(v[j]); } } } }
  const med = a => a.sort((p, q) => p - q)[a.length >> 1], fc = ring.map(med);
  const isF = v => Math.hypot(v[0] - fc[0], v[1] - fc[1], v[2] - fc[2]) < 34;
  const yAt = (a, b, x) => a[1] + (b[1] - a[1]) * (x - a[0]) / ((b[0] - a[0]) || 1);
  const xs = Q.flat().map(p => p[0]); let XL = Math.min(...xs), XR = Math.max(...xs);
  if (XL < .03 * W) XL = 0; if (XR > .97 * W) XR = W - 1;
  // Reihen bilden
  const rows = [];
  Q.forEach((q, i) => { const t = Math.min(q[0][1], q[1][1]), b = Math.max(q[2][1], q[3][1]); const r = rows.find(r => Math.min(b, r.b) - Math.max(t, r.t) > .5 * Math.min(b - t, r.b - r.t)); if (r) { r.ids.push(i); r.t = Math.min(r.t, t); r.b = Math.max(r.b, b); } else rows.push({ids: [i], t, b}); });
  const add = [];
  for (const r of rows) {
   const qs = r.ids.map(i => Q[i]);
   // Ober-/Unterkante als Gerade durch die Ecken der Reihe
   const fit = pts => { const n = pts.length, mx = pts.reduce((s, p) => s + p[0], 0) / n, my = pts.reduce((s, p) => s + p[1], 0) / n; let sxx = 0, sxy = 0; for (const p of pts) { sxx += (p[0] - mx) ** 2; sxy += (p[0] - mx) * (p[1] - my); } const m = sxx > 1 ? sxy / sxx : 0; return x => my + m * (x - mx); };
   const top = fit(qs.flatMap(q => [q[0], q[1]])), bot = fit(qs.flatMap(q => [q[3], q[2]]));
   const hMed = med(qs.map(q => (q[3][1] - q[0][1] + q[2][1] - q[1][1]) / 2)); if (hMed < 12) continue;
   const cov = x => qs.some(q => { const ym = (top(x) + bot(x)) / 2; const xl = q[0][0] + (q[3][0] - q[0][0]) * ((ym - q[0][1]) / ((q[3][1] - q[0][1]) || 1)), xr = q[1][0] + (q[2][0] - q[1][0]) * ((ym - q[1][1]) / ((q[2][1] - q[1][1]) || 1)); return x >= xl - 2 && x <= xr + 2; });
   const bar = [];
   for (let x = Math.round(XL); x <= Math.round(XR); x++) { const t = top(x), b = bot(x); let n = 0, fr = 0; for (let y = t + (b - t) * .1; y < b - (b - t) * .1; y += 2) { n++; if (isF(px(x, y))) fr++; } bar.push(n ? fr / n > .85 : true); }
   // freie Abschnitte zwischen Streben
   let x = 0; const N = bar.length, minW = Math.max(8, .25 * hMed);
   while (x < N) {
    if (bar[x]) { x++; continue; }
    let e = x; while (e < N && !bar[e]) e++;
    let xa = XL + x, xb = XL + e - 1;
    // Flügelrahmen (andere Farbe als der Blendrahmen): Ende an durchgehende senkrechte Kante nahe dem Rand legen
    const lumv = v => .299 * v[0] + .587 * v[1] + .114 * v[2];
    const vfrac = u => { let m = 0, cnt = 0; for (let y = top(u) + (bot(u) - top(u)) * .05; y < bot(u) - (bot(u) - top(u)) * .05; y += 2) { cnt++; if (Math.abs(lumv(px(u + 2, y)) - lumv(px(u - 2, y))) > 22) m++; } return cnt ? m / cnt : 0; };
    { const w0 = xb - xa; let best = 0, bu = -1; for (let u = xa + 2; u < xa + w0 * .3; u++) { const v = vfrac(u); if (v > best) { best = v; bu = u; } } if (best > .8) xa = bu + 2;
      best = 0; bu = -1; for (let u = xb - 2; u > xb - w0 * .3; u--) { const v = vfrac(u); if (v > best) { best = v; bu = u; } } if (best > .8) xb = bu - 2; }
    const w = xb - xa;
    let c = 0; for (let u = xa; u <= xb; u++) if (cov(u)) c++;
    if (w >= minW && c < .2 * (w + 1)) {
     const q = [[xa, top(xa)], [xb, top(xb)], [xb, bot(xb)], [xa, bot(xa)]];
     // Glas, nicht Wand: Inhalt muss heller oder bunter als der Rahmen sein
     let fr = 0, n = 0; for (let u = xa; u <= xb; u += 2) for (let y = top(u) + 3; y < bot(u) - 3; y += 3) { n++; if (isF(px(u, y))) fr++; }
     const wMax = Math.max(...Q.map(q => Math.max(q[1][0], q[2][0]) - Math.min(q[0][0], q[3][0])));
     // keine durchgehende senkrechte Kante im Inneren (Wand/Rahmenkante statt Glas)
     const lum = v => .299 * v[0] + .587 * v[1] + .114 * v[2]; let vEdge = false;
     for (let u = xa + Math.max(3, w * .12); u <= xb - Math.max(3, w * .12) && !vEdge; u++) { let m = 0, cnt = 0; for (let y = top(u) + 3; y < bot(u) - 3; y += 2) { cnt++; if (Math.abs(lum(px(u + 2, y)) - lum(px(u - 2, y))) > 22) m++; } if (cnt && m / cnt > .92) vEdge = true; }
     // laut Segmentierung Glas/Außenbereich (keine Wand)
     let gl = 0, km = [];
     for (const R of RS) { if (!R.K || R.k == null) continue; const kq = q.map(([x, y]) => [x / k * R.k, y / k * R.k]), mm = qmask(kq, R.W, R.H); let g2 = 0; for (const i of mm) g2 += R.K[i]; if (mm.length && (!km.length || g2 / mm.length > gl / km.length)) { gl = g2; km = mm; } }
     if (n && fr / n < .5 && w <= 1.5 * wMax && km.length && !vEdge && (gl / km.length > .55 || ((XL + x <= 1 || XL + e - 1 >= W - 2) && fr / n < .2))) add.push(q);
    }
    x = e;
   }
  }
  for (const q of add) { const qq = q.map(([x, y]) => [x / k, y / k]), m = new Set(qmask(qq.map(([x, y]) => [x * f, y * f]), GW, GH)); if (m.size && sel.every(o => inter(m, o.m) < .15 * m.size)) sel.push({q: qq, sc: .5, v: 0, m}); }
 }
 // Hauptfunktion: liefert Scheiben (Vierecke im Koordinatensystem von src) oder null
 async function detect(cv, src, extra) {
  // mehrere Auflösungen, Ergebnis per Abstimmung: stabil gegen Bildgröße/Zuschnitt, findet auch kleine Flügel
  const runs = [];
  for (const md of [640, 760, 900]) { const r = await detectAt(cv, src, extra, md); if (r && r.panes.length) runs.push(r); }
  if (!runs.length) return null;
  // zweiter Durchgang auf dem Fensterausschnitt: mehr Auflösung für kleine Flügel
  {
   const pts = runs.flatMap(r => r.panes.flat()), xs = pts.map(p => p[0]), ys = pts.map(p => p[1]);
   let x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys); const mx = (x1 - x0) * .1, my = (y1 - y0) * .1;
   x0 = Math.max(0, Math.floor(x0 - mx)); y0 = Math.max(0, Math.floor(y0 - my)); x1 = Math.min(src.width, Math.ceil(x1 + mx)); y1 = Math.min(src.height, Math.ceil(y1 + my));
   if ((x1 - x0) * (y1 - y0) < .7 * src.width * src.height && x1 - x0 > 50 && y1 - y0 > 50) {
    const cc = document.createElement('canvas'); cc.width = x1 - x0; cc.height = y1 - y0; cc.getContext('2d', {willReadFrequently: true}).drawImage(src, -x0, -y0);
    const ex = (extra || []).map(q => q.map(([x, y]) => [x - x0, y - y0]));
    for (const md of [640, 900]) { const r = await detectAt(cv, cc, ex, md); if (r && r.panes.length) { r.panes = r.panes.map(q => q.map(([x, y]) => [x + x0, y + y0])); runs.push(r); } }
   }
  }
  const f = Math.min(1, 320 / Math.max(src.width, src.height)), GW = Math.ceil(src.width * f) + 1, GH = Math.ceil(src.height * f) + 1;
  const all = [];
  runs.forEach((r, ri) => r.panes.forEach((q, j) => all.push({q, ri, sc: r.sc[j], m: new Set(qmask(q.map(([x, y]) => [x * f, y * f]), GW, GH))})));
  const iou = (a, b) => { const i = inter(a.m, b.m); return i / (a.m.size + b.m.size - i || 1); };
  for (const c of all) { const v = new Set([c.ri]); for (const o of all) if (o.ri !== c.ri && iou(c, o) > .6) v.add(o.ri); c.v = v.size; c.a = c.m.size; }
  const need = runs.length >= 3 ? 2 : 1, sel = [];
  for (const c of all.filter(c => c.v >= need && c.a > 0).sort((p, q) => q.v - p.v || q.sc * q.a ** .3 - p.sc * p.a ** .3))
   if (sel.every(o => inter(c.m, o.m) < .15 * Math.min(c.a, o.a))) sel.push(c);
  alignRows(sel);
  try { gridFill(src, sel, f, GW, GH, runs); } catch (e) { console.warn('gridFill', e); }
  const ctr = q => [q.reduce((s, p) => s + p[0], 0) / 4, q.reduce((s, p) => s + p[1], 0) / 4];
  sel.sort((a, b) => { const A = ctr(a.q), B = ctr(b.q), hh = Math.min(...a.q.map(p => p[1])) - Math.max(...a.q.map(p => p[1])); return Math.abs(A[1] - B[1]) < Math.abs(hh) * .5 ? A[0] - B[0] : A[1] - B[1]; });
  return sel.length ? sel.map(c => c.q) : null;
 }
 async function detectAt(cv, src, extra, md) {
  const k = Math.min(1, md / Math.max(src.width, src.height)), W = Math.round(src.width * k), H = Math.round(src.height * k);
  const c = document.createElement('canvas'); c.width = W; c.height = H; const g = c.getContext('2d', {willReadFrequently: true}); g.drawImage(src, 0, 0, W, H);
  const px = g.getImageData(0, 0, W, H).data, s = await segment(px, W, H), K = glassMask(s, W, H);
  if (!K.some(v => v)) return null;
  const rgb = new Uint8Array(W * H * 3), O = new Uint8Array(W * H);
  for (let i = 0; i < W * H; i++) { rgb[i * 3] = px[i * 4]; rgb[i * 3 + 1] = px[i * 4 + 1]; rgb[i * 3 + 2] = px[i * 4 + 2]; O[i] = OUT.has(s[i]) ? 1 : 0; }
  // lange Kanten für das Anlegen des Fenstervierecks
  const m = cv.matFromImageData(new ImageData(px, W, H)), gr = new cv.Mat(), ed = new cv.Mat(), ln = new cv.Mat();
  cv.cvtColor(m, gr, cv.COLOR_RGBA2GRAY); cv.GaussianBlur(gr, gr, new cv.Size(5, 5), 0); cv.Canny(gr, ed, 40, 110);
  cv.HoughLinesP(ed, ln, 1, Math.PI / 360, 30, Math.min(H, W) * .05, 5);
  const segs = []; for (let i = 0; i < ln.rows; i++) segs.push(Array.from(ln.data32S.slice(i * 4, i * 4 + 4)));
  m.delete(); gr.delete(); ed.delete(); ln.delete();
  const I = {W, H, K, rgb, O, segs, u: Math.max(W, H) / 640}, cands = [];
  for (const exp of [1.04, 1.1, 1.18]) for (const q of runOnce(cv, I, exp, [.4, .5, .6])) cands.push(score(I, q));
  I.vpRect = vpSetup(I);
  if (I.vpRect) for (const exp of [1.04, 1.12]) for (const q of runOnce(cv, I, exp, [.4, .5, .6])) cands.push(score(I, q));
  for (const q of frameHoles(cv, I)) { const c = score(I, q); if (q.fill > .95) c.sc *= 1.3; cands.push(c); }
  for (const q of extra || []) cands.push(score(I, q.map(([x, y]) => [x * k, y * k])));
  let sel = select(cands.filter(c => c.gf >= .5 && c.sc >= .2));
  if (!sel.length) return null;
  // Lesereihenfolge: Zeilen von oben, dann links nach rechts
  const ctr = q => [q.reduce((s, p) => s + p[0], 0) / 4, q.reduce((s, p) => s + p[1], 0) / 4];
  sel.sort((a, b) => { const A = ctr(a.q), B = ctr(b.q), hh = Math.min(...a.q.map(p => p[1])) - Math.max(...a.q.map(p => p[1])); return Math.abs(A[1] - B[1]) < Math.abs(hh) * .5 ? A[0] - B[0] : A[1] - B[1]; });
  // deutlich dunkler als die übrigen Scheiben -> Wand/Rahmen, kein Glas
  const lum = c => { let t = 0, n = 0; for (const i of c.mask) { t += .299 * rgb[i * 3] + .587 * rgb[i * 3 + 1] + .114 * rgb[i * 3 + 2]; n++; } return n ? t / n : 0; };
  const Ls = sel.map(lum), Lmax = Math.max(...Ls); sel = sel.filter((c, i) => Ls[i] >= .3 * Lmax);
  return {K, W, H, k, q: sel.reduce((t, c) => t + c.sc * c.a, 0) / (W * H), sc: sel.map(c => c.sc), panes: sel.map(c => c.q.map(([x, y]) => [x / k, y / k]))};
 }
 window.FensterKI = {detect, warm: () => session().catch(() => null)};
})();

// Wasm side of the Phase 2 parity gate: drives the published package with the same inputs
// `examples/reference.rs` uses natively, and prints the same digests in the same format.
//
//   node harness.mjs <file.edf>
//
// Any difference between the two outputs means the web viewer and the desktop app would draw
// the same recording differently — the one failure mode this whole architecture exists to
// prevent, so the comparison is exact, not approximate.
import fs from 'node:fs';
import { Recording } from './pkg-node/phasic_core_wasm.js';

const digest = (v) => {
  let sum = 0, wsum = 0;
  for (let i = 0; i < v.length; i++) { sum += v[i]; wsum += (i + 1) * v[i]; }
  return [sum, wsum];
};
// Match Rust's `{:.12e}` exactly.  Rust writes `2.5e4` / `2.5e-4`: no `+` on a positive
// exponent and no zero padding, where JS `toExponential` gives `2.5e+4`.  Formatting only —
// the mantissa digits are compared as-is.
const e12 = (x) => x.toExponential(12).replace(/e\+?(-?)0*(\d)/, 'e$1$2');

const bytes = new Uint8Array(fs.readFileSync(process.argv[2]));
const rec = new Recording(bytes);

const [t0, t1, target] = [10.0, 40.0, 2000];
const filtersJson = JSON.stringify([
  { kind: { HighPass: { cutoff_hz: 0.5,  order: 2 } }, enabled: true },
  { kind: { LowPass:  { cutoff_hz: 40.0, order: 4 } }, enabled: true },
  { kind: { Notch:    { freq_hz: 50.0,   q: 30.0  } }, enabled: true },
]);
const montageJson = JSON.stringify({ Bipolar: { pairs: [[0, 1], [2, 3], [4, 5]] } });

const view = rec.decode(t0, t1, target, filtersJson, montageJson);

console.log(`format        ${rec.format}`);
console.log(`sfreq         ${rec.sfreq.toFixed(6)}`);
console.log(`duration_s    ${rec.duration_s.toFixed(9)}`);
console.log(`n_channels    ${rec.n_channels}`);
console.log(`view_channels ${view.n_channels}`);
console.log(`n_points      ${view.n_points}`);
console.log(`row_height_uv ${e12(view.row_height_uv)}`);

for (let ch = 0; ch < view.n_channels; ch++) {
  const v = view.vertices(ch);
  const [s, w] = digest(v);
  console.log(`vertices[${ch}]   ${e12(s)} ${e12(w)} n=${v.length}`);
}

const p = rec.psd(0, t0, t1);
const [fsum, fw] = digest(p.freqs);
const [psum, pw] = digest(p.psd);
console.log(`psd_freqs     ${e12(fsum)} ${e12(fw)} n=${p.freqs.length}`);
console.log(`psd_values    ${e12(psum)} ${e12(pw)} n=${p.psd.length}`);

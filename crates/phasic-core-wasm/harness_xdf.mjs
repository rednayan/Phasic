// Wasm side of the XDF parity gate: drives the published package over the same conformance
// fixtures `examples/reference_xdf.rs` reads natively, printing the same lines.
//
//   node harness_xdf.mjs ../../tests/data/xdf/*.xdf
//
// XDF is the format the "extract the core whole" decision was made for. If these two outputs
// differ, that decision bought nothing — so the comparison is exact.
import fs from 'node:fs';
import path from 'node:path';
import { XdfSession, xdf_scan } from './pkg-node/phasic_core_wasm.js';

const digest = (v) => {
  let sum = 0, wsum = 0;
  for (let i = 0; i < v.length; i++) { sum += v[i]; wsum += (i + 1) * v[i]; }
  return [sum, wsum];
};
// Rust's `{:.12e}`: no `+` on a positive exponent, no zero padding.
const e12 = (x) => x.toExponential(12).replace(/e\+?(-?)0*(\d)/, 'e$1$2');
const f = (x, n) => x.toFixed(n);
// Rust's `{:?}` on a &str — quoted, with the usual escapes.
const dbg = (s) => JSON.stringify(s);

for (const p of process.argv.slice(2)) {
  const bytes = new Uint8Array(fs.readFileSync(p));
  console.log(`── ${path.basename(p)}`);

  let scanned = 0;
  try { scanned = JSON.parse(xdf_scan(bytes)).length; } catch { scanned = 0; }
  console.log(`  scan_streams  ${scanned}`);

  let sess;
  try {
    sess = new XdfSession(bytes);
  } catch (e) {
    console.log(`  read_error    ${e.message ?? e}`);
    continue;
  }

  const streams = JSON.parse(sess.streams_json);
  const markers = JSON.parse(sess.markers_json);
  const unsupported = JSON.parse(sess.unsupported_json);
  console.log(`  streams       ${streams.length}`);
  console.log(`  markers       ${markers.length}`);
  console.log(`  unsupported   ${unsupported.length}`);

  let ms = 0, mw = 0;
  markers.forEach((m, i) => { ms += m.onset_s; mw += (i + 1) * m.onset_s; });
  console.log(`  marker_onsets ${e12(ms)} ${e12(mw)}`);

  for (const s of streams) {
    console.log(`  stream[${s.index}]     id=${s.id} name=${dbg(s.name)} type=${dbg(s.type)} ` +
                `sfreq=${f(s.sfreq, 6)} ch=${s.n_channels} dur=${f(s.duration_s, 9)} ` +
                `origin=${f(s.time_origin_s, 9)}`);
    const view = sess.decode(s.index, 0, Math.max(s.duration_s, 1e-9), 512, '[]', 'null');
    console.log(`    n_points    ${view.n_points}`);
    for (let ch = 0; ch < Math.min(view.n_channels, 4); ch++) {
      const [a, b] = digest(view.samples(ch));
      console.log(`    ch${ch}         ${e12(a)} ${e12(b)}`);
    }
    view.free();
  }
  sess.free();
}

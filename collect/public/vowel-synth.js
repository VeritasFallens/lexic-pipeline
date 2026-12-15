// Vowel synthesiser for collect/vowels.html ("Play with vowels"): a small cascade formant synthesiser (Klatt 1980
// style) and the chart -> formant mapping. One file, three hosts: loaded with <script> on the page (mapping only),
// with audioWorklet.addModule() (registers the processor), and with require() in Node (tests: render a vowel to WAV and
// measure it with Praat). It is a teaching toy: a buzz shaped by the same resonances the analysis measures. It is not
// a model of any speaker and its numbers are not reference values.

// ---------------------------------------------------------------- chart position -> formants
// x: 0 front .. 1 back (within the row), y: 0 close .. 1 open, r: lip rounding 0..1. Values are for a lower adult
// voice and scaled for the others. Anchors are rounded textbook values (Peterson & Barney 1952, Hillenbrand et al.
// 1995 male means; cardinal-vowel literature for the unrounded back and front rounded corners), interpolated on a log
// scale. Rounding lengthens the vocal tract at the lips: it lowers F2 (far more for back vowels) and F3, and F1 a little.
const VOICES = {
  low:   { s: 1.00, f0: 115 },   // typical adult male tract and pitch
  high:  { s: 1.17, f0: 205 },   // typical adult female
  child: { s: 1.32, f0: 265 },
};
const lerpLog = (a, b, t) => a * Math.pow(b / a, t);
function vowelFormants(x, y, r, voice, rhotic) {
  const v = VOICES[voice] || VOICES.low, s = v.s;
  const f1 = lerpLog(280, 800, y) * (1 - 0.05 * r);
  const f2front = lerpLog(2300, 1600, y), f2back = lerpLog(1350, 1050, y);
  let f2 = lerpLog(f2front, f2back, x) * (1 - r * (0.18 + 0.22 * x) * (1 - 0.4 * y));
  let f3 = (2500 + 500 * (1 - x) * (1 - y)) * (1 - 0.12 * r);
  if (rhotic) { f3 = 1700; f2 = Math.min(f2, 1500); }    // r-colouring: F3 drops towards F2 (the cue the analysis uses for rhoticity)
  f3 = Math.max(f3, f2 + 300);
  return { f1: f1 * s, f2: f2 * s, f3: f3 * s, f4: 3500 * s, f5: 4500 * s, f0: v.f0, s };
}

// IPA chart, standard positions; [unrounded, rounded] at each point (null where the chart has no symbol).
const IPA = [
  [0, 0, "i", "y"], [0.5, 0, "ɨ", "ʉ"], [1, 0, "ɯ", "u"],
  [0.22, 0.17, "ɪ", "ʏ"], [0.78, 0.17, null, "ʊ"],
  [0, 1 / 3, "e", "ø"], [0.5, 1 / 3, "ɘ", "ɵ"], [1, 1 / 3, "ɤ", "o"],
  [0.5, 0.5, "ə", null],
  [0, 2 / 3, "ɛ", "œ"], [0.5, 2 / 3, "ɜ", "ɞ"], [1, 2 / 3, "ʌ", "ɔ"],
  [0, 0.83, "æ", null], [0.5, 0.83, "ɐ", null],
  [0, 1, "a", "ɶ"], [1, 1, "ɑ", "ɒ"],
];
// English keywords: roughly where a General American speaker says them (x, y, rounding). Approximate by design.
const WORDS = [
  ["fleece", 0.03, 0.02, 0], ["kit", 0.24, 0.2, 0], ["dress", 0.1, 0.58, 0], ["trap", 0.06, 0.84, 0],
  ["strut", 0.74, 0.62, 0], ["lot", 0.94, 0.96, 0], ["thought", 0.98, 0.72, 0.55], ["foot", 0.72, 0.2, 0.55],
  ["goose", 0.55, 0.04, 0.75], ["comma", 0.5, 0.5, 0],
];
// Glides (diphthongs), General American, start -> end; English keyword names.
const GLIDES = [
  ["price", [0.62, 0.95, 0], [0.26, 0.22, 0]], ["mouth", [0.45, 0.95, 0], [0.74, 0.22, 0.6]],
  ["choice", [0.98, 0.66, 0.7], [0.22, 0.2, 0]], ["face", [0.05, 0.36, 0], [0.16, 0.12, 0]],
  ["goat", [0.86, 0.38, 0.6], [0.74, 0.2, 0.7]],
];

// ---------------------------------------------------------------- the synthesiser
class VowelSynth {
  constructor(sr) {
    this.sr = sr;
    this.cur = { f0: 115, f1: 500, f2: 1500, f3: 2500, f4: 3500, f5: 4500, s: 1 };
    this.tgt = Object.assign({}, this.cur);
    this.tau = 0.03; this.gate = 0; this.env = 0;
    this.phase = 0; this.jit = 1; this.shim = 1; this.vib = 0; this.tilt = 0;
    this.y1 = new Float64Array(5); this.y2 = new Float64Array(5);
    this.A = new Float64Array(5); this.B = new Float64Array(5); this.C = new Float64Array(5);
    this.k = 0; this.seed = 22222;
    this.coeffs();
  }
  rand() { this.seed = (this.seed * 1103515245 + 12345) & 0x7fffffff; return this.seed / 0x7fffffff; }
  // {f0,f1..f5,s, gate (0/1), tau (s): glide time constant; snap: jump there (a fresh note)}
  set(p) {
    for (const k in this.tgt) if (p[k] != null) this.tgt[k] = p[k];
    if (p.tau != null) this.tau = p.tau;
    if (p.snap) Object.assign(this.cur, this.tgt);
    if (p.gate != null) this.gate = p.gate;
  }
  coeffs() {
    const c = this.cur, F = [c.f1, c.f2, c.f3, c.f4, c.f5], s = c.s, BW = [70 * s, 90 * s, 150 * s, 250 * s, 300 * s];
    for (let i = 0; i < 5; i++) {
      const f = Math.min(F[i], this.sr * 0.45), r = Math.exp(-Math.PI * BW[i] / this.sr);
      this.B[i] = 2 * r * Math.cos(2 * Math.PI * f / this.sr); this.C[i] = -r * r; this.A[i] = 1 - this.B[i] - this.C[i];
    }
    this.lev = Math.pow(800 * s / c.f1, 0.6);   // close vowels come out ~12 dB below open ones; keep about half that (natural vowels differ ~5 dB)
  }
  render(out) {
    const sr = this.sr, a = Math.exp(-1 / (Math.max(0.002, this.tau) * sr)), c = this.cur, t = this.tgt;
    const atk = Math.exp(-1 / (0.012 * sr)), rel = Math.exp(-1 / (0.07 * sr)), OQ = 0.6;
    for (let n = 0; n < out.length; n++) {
      for (const k in t) c[k] = t[k] + (c[k] - t[k]) * a;
      if ((this.k++ & 15) === 0) this.coeffs();
      this.env = this.gate + (this.env - this.gate) * (this.gate > this.env ? atk : rel);
      if (this.env < 1e-4 && !this.gate) { out[n] = 0; continue; }
      // glottal source: KLGLOTT88-like flow derivative over the open phase, with jitter, shimmer and a slow vibrato
      this.vib += 5.1 / sr; const f0 = c.f0 * this.jit * (1 + 0.006 * Math.sin(2 * Math.PI * this.vib));
      this.phase += f0 / sr;
      if (this.phase >= 1) { this.phase -= 1; this.jit = 1 + (this.rand() - 0.5) * 0.012; this.shim = 1 + (this.rand() - 0.5) * 0.08; }
      let g = 0;
      if (this.phase < OQ) { const u = this.phase / OQ; g = (2 * u - 3 * u * u) * this.shim; }
      this.tilt = g * 0.65 + this.tilt * 0.35;                                         // gentle spectral tilt
      let x = this.tilt + (this.rand() - 0.5) * (this.phase < OQ ? 0.05 : 0.015);      // a little breath
      for (let i = 0; i < 5; i++) { const y = this.A[i] * x + this.B[i] * this.y1[i] + this.C[i] * this.y2[i]; this.y2[i] = this.y1[i]; this.y1[i] = y; x = y; }
      out[n] = Math.tanh(x * 0.13 * this.lev * this.env);                              // level set by test: peaks -12..-5 dBFS; tanh only guards
    }
  }
}

if (typeof registerProcessor === "function") {
  registerProcessor("vowel-synth", class extends AudioWorkletProcessor {
    constructor() { super(); this.s = new VowelSynth(sampleRate); this.port.onmessage = e => this.s.set(e.data); }
    process(_, outputs) { const o = outputs[0]; this.s.render(o[0]); for (let i = 1; i < o.length; i++) o[i].set(o[0]); return true; }
  });
}
if (typeof module !== "undefined" && module.exports) module.exports = { VowelSynth, vowelFormants, VOICES, IPA, WORDS, GLIDES };

// Breakout radar: reads each /input/<id>.in snapshot and writes /output/<id>.out = {"ranked":[ids]}.
// Model (fitted offline on the 12 public practice weeks):
//  1. Week kind from platform drift: PI = 20%-trimmed mean of the spike-robust 14-day log-slopes of all games aged
//     >= 14 days. none < -0.018 <= quiet < -0.003 <= normal < 0.0132 <= viral.
//  2. Each eligible game gets a breakout probability:
//     - regular games: spike-robust level L and slope s over the last 12 days; project 30 days of visits with the
//       game's own growth (s minus platform drift D) lasting H = 8*exp(0.6*q) days, plus 1.5*D per day of drift;
//       q = staying power from favorites share and session length. p = logistic(a + b*z + c*30D), z = log(total/100k).
//     - launches (<= 7 days of history): log 30-day multiplier from a regression on q, drift, size, decline from peak.
//  3. List length by kind: none -> [], quiet (2-4 breakouts) -> 2, normal (4-8) -> 6, viral (11-18) -> 10.
const fs = process.getBuiltinModule('node:fs');
const path = process.getBuiltinModule('node:path');

type Game = {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

// Fitted constants.
const BS = 1.0, BD = 1.5, LH0 = Math.log(8), HQ = 0.6; // regular-game projection
const LB = [-0.124883, 0.372762, 0.567838, -0.244461, 0.291964, -1.251292, 0.249028]; // launch log-multiplier
const REG_LINK = [-1.153973, 2.189788, 0.429365];
const LAUNCH_LINK = [-0.649749, 1.668475, 1.400662];
const CUTS = [-0.018, -0.003, 0.0132]; // platform index: none | quiet | normal | viral
const ELIGIBLE = 25000;
const WIN = 12; // days of history behind each level/slope fit

const median = (v: number[]): number => {
  if (v.length === 0) return NaN;
  const s = [...v].sort((a, b) => a - b);
  const h = s.length >> 1;
  return s.length % 2 ? s[h] : (s[h - 1] + s[h]) / 2;
};

// Least-squares fit of y on 0..n-1: [fitted value at the last point, slope].
const fitLs = (y: number[]): [number, number] => {
  const n = y.length;
  if (n < 2) return [y[n - 1], 0];
  const xm = (n - 1) / 2;
  let ym = 0;
  for (const v of y) ym += v;
  ym /= n;
  let sxy = 0, sxx = 0;
  for (let i = 0; i < n; i++) {
    sxy += (i - xm) * (y[i] - ym);
    sxx += (i - xm) * (i - xm);
  }
  const s = sxy / sxx;
  return [ym + s * (n - 1 - xm), s];
};

const logs = (a: number[]): number[] => a.map((v) => Math.log(v + 1));
const slope = (d: number[]): number => (d.length < 2 ? 0 : fitLs(logs(d))[1]);
const clip = (v: number, lo: number, hi: number): number => Math.min(Math.max(v, lo), hi);

type Parsed = { act: number; spike: boolean; L: number; s: number; a: number[] };

// Current level and slope, ignoring a one-day spike and its fade (the pre-spike baseline is projected forward).
const parse = (d: number[], win = WIN): Parsed => {
  const n = d.length;
  let first = 0;
  while (first < n && !(d[first] > 0)) first++;
  const act = n - first;
  const a = d.slice(first);
  if (act === 0) return { act, spike: false, L: 0, s: 0, a };
  let start = -1, base = 0;
  let j = 3;
  while (j < a.length) {
    const m = median(a.slice(j - 3, j));
    if ((a[j] + 1) / (m + 1) > 3.5) {
      start = j;
      base = m;
      let k = j + 1;
      while (k < a.length && a[k] > 2 * base + 2) k++;
      j = k + 3;
    } else j++;
  }
  if (start >= 0) {
    const fit = fitLs(logs(a.slice(Math.max(0, start - win), start)));
    const s = clip(fit[1], -0.1, 0.1);
    const lv = fit[0] + s * (a.length - start);
    return { act, spike: true, L: Math.exp(lv) - 1, s, a };
  }
  const fit = fitLs(logs(a.slice(-win)));
  return { act, spike: false, L: Math.exp(fit[0]) - 1, s: fit[1], a };
};

const sigmoid = (t: number): number => 1 / (1 + Math.exp(-t));

const probability = (g: Game, D: number): number => {
  const p = parse(g.daily_visits);
  if (p.act === 0) return 0;
  const v = g.visits;
  const fav = v > 0 ? g.favorites / v : 0;
  const q = Math.log(fav + 0.003) - Math.log(0.047) + 0.7 * (Math.log(Math.max(g.avg_session_min, 0.1)) - Math.log(13));
  const D30 = D * 30;
  const launch = p.act <= 7 && !p.spike && (p.act < g.daily_visits.length || g.days_since_release <= 7);
  if (launch) {
    const tail = p.a.slice(-3);
    const L3 = tail.reduce((x, y) => x + y, 0) / tail.length;
    const peak = Math.max(...p.a);
    const f = [1, q, D30, Math.log(L3 + 1) - 7, p.act === 1 ? 1 : 0, Math.log((peak + 1) / (L3 + 1)), q * D30];
    let m = 0;
    for (let i = 0; i < f.length; i++) m += LB[i] * f[i];
    const z = Math.log((v + 30 * L3 * Math.exp(m) + 1) / 1e5);
    return sigmoid(LAUNCH_LINK[0] + LAUNCH_LINK[1] * z + LAUNCH_LINK[2] * D30);
  }
  const H = Math.exp(LH0 + HQ * q);
  const own = clip(p.s - D, -0.3, 0.3);
  let F = 0;
  for (let k = 1; k <= 30; k++) F += Math.exp(BS * own * Math.min(k, H) + BD * D * k);
  const z = Math.log((v + p.L * F + 1) / 1e5);
  return sigmoid(REG_LINK[0] + REG_LINK[1] * z + REG_LINK[2] * D30);
};

const rank = (games: Game[]): string[] => {
  const big = games.filter((g) => g.visits >= ELIGIBLE).map((g) => slope(g.daily_visits));
  const D = big.length ? median(big) : 0;
  const old = games
    .filter((g) => g.days_since_release >= 14)
    .map((g) => {
      const p = parse(g.daily_visits, 14);
      return p.act >= 14 ? p.s : slope(g.daily_visits);
    })
    .sort((x, y) => x - y);
  const cut = Math.floor(old.length * 0.2);
  const mid = old.length > 2 * cut ? old.slice(cut, old.length - cut) : old;
  const pi = mid.length ? mid.reduce((x, y) => x + y, 0) / mid.length : 0;
  if (pi < CUTS[0]) return []; // a week where nothing breaks out
  const k = pi < CUTS[1] ? 2 : pi < CUTS[2] ? 6 : 10; // quiet | normal | viral
  return games
    .filter((g) => g.visits < ELIGIBLE)
    .map((g, i) => ({ id: g.id, p: probability(g, D), i }))
    .sort((x, y) => y.p - x.p || x.i - y.i)
    .slice(0, k)
    .map((x) => x.id);
};

const inDir = process.env.MAKEFUN_INPUT_DIR || '/input';
const outDir = process.env.MAKEFUN_OUTPUT_DIR || '/output';
fs.mkdirSync(outDir, { recursive: true });
for (const file of fs.readdirSync(inDir).filter((f: string) => f.endsWith('.in')).sort()) {
  let ranked: string[] = [];
  try {
    let text = fs.readFileSync(path.join(inDir, file), 'utf8');
    if (text.charCodeAt(0) === 0xfeff) text = text.slice(1);
    const snap = JSON.parse(text);
    const games: Game[] = (snap.games || []).map((g: any) => ({
      id: String(g.id),
      visits: Number(g.visits) || 0,
      favorites: Number(g.favorites) || 0,
      avg_session_min: Number(g.avg_session_min) || 0,
      days_since_release: Number(g.days_since_release) || 1,
      daily_visits: Array.isArray(g.daily_visits) ? g.daily_visits.map((x: any) => Math.max(Number(x) || 0, 0)) : [],
    }));
    ranked = rank(games);
  } catch {
    ranked = [];
  }
  fs.writeFileSync(path.join(outDir, file.slice(0, -3) + '.out'), JSON.stringify({ ranked }) + '\n');
}

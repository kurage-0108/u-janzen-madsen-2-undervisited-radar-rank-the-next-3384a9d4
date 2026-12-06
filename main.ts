// Undervisited Radar — names the small Roblox titles (under 25,000 visits) most likely to pass 100,000 visits within
// the 30 days after a snapshot, likeliest first.
//
// Input/output: every <id>.in snapshot in the input directory gets an <id>.out answer, {"ranked":[ids]}. The grader
// mounts /input and /output and also names them in MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR, so the same variables
// point the program at local folders:   MAKEFUN_INPUT_DIR=examples MAKEFUN_OUTPUT_DIR=out node main.ts
//
// The forecast makes three passes over a snapshot (every constant below was fitted offline on the 12 public practice
// weeks):
//   1. Trend: each daily series is read as a straight line on a log(1 + visits) scale. A lone spike, one day far above
//      the days before it, is cut out together with its fading tail, and the trend from before it is carried forward.
//   2. Platform: the trimmed mean slope of the established games tells what kind of week this is — nothing / quiet /
//      normal / viral — and so how many games to name (0 / 2 / 6 / 10). The median slope of the big games is the
//      drift every projection rides on.
//   3. Odds: each eligible game's next 30 days are projected, and log(projected total / 100k) becomes a breakout
//      probability through a logistic link: one model for steady games, one for launches with under a week of data.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ── The contract ────────────────────────────────────────────────────────────────────────────────────────────────────
const VISIT_CAP = 25_000; // only games strictly below this many total visits may be named
const BREAKOUT_LINE = 100_000; // the total a breakout reaches by the end of the forecast window
const FORECAST_DAYS = 30; // days after the snapshot that the outcome covers

// ── 1. Trend reading ────────────────────────────────────────────────────────────────────────────────────────────────
const GAME_WINDOW = 12; // trailing active days behind each game's level and slope
const SPIKE_RATIO = 3.5; // (day + 1) / (median of the days before + 1) above this starts a spike ...
const SPIKE_LOOKBACK = 3; // ... where the median is taken over this many days
const PRE_SPIKE_SLOPE_CAP = 0.1; // |log-slope per day| carried forward past a spike

// ── 2. Platform and week kind ───────────────────────────────────────────────────────────────────────────────────────
const WEEK_WINDOW = 14; // the slopes behind the week index span the whole fortnight ...
const ESTABLISHED_AGE = 14; // ... and come only from games at least this many days old
const WEEK_TRIM = 0.2; // share of those slopes dropped from each end before averaging
// The week index sorts the snapshot into a kind of week, which fixes the list length.
const WEEK_KINDS = [
  { below: -0.018, picks: 0 }, // nothing breaks out: only the empty list scores
  { below: -0.003, picks: 2 }, // quiet week, 2–4 breakouts
  { below: 0.0132, picks: 6 }, // normal week, 4–8 breakouts
];
const VIRAL_PICKS = 10; // viral week, 11–18 breakouts: fill the list

// ── 3a. Staying power (favourites and session length) ──────────────────────────────────────────────────────────────
const FAV_SMOOTHING = 0.003; // added to the favourite share before taking its log
const FAV_TYPICAL = 0.047; // the favourite share of an ordinary game
const SESSION_FLOOR = 0.1; // minutes
const SESSION_TYPICAL = 13; // minutes, an ordinary game's average session
const SESSION_WEIGHT = 0.7; // weight of session length against the favourite share

// ── 3b. Steady games ────────────────────────────────────────────────────────────────────────────────────────────────
const HORIZON_DAYS = 8; // days an ordinary game keeps growing on its own ...
const HORIZON_PER_POWER = 0.6; // ... stretched by a factor e^(0.6 × staying power)
const OWN_GROWTH_CAP = 0.3; // |own log-growth per day| beyond the platform drift
const OWN_GROWTH_WEIGHT = 1.0;
const DRIFT_WEIGHT = 1.5; // the platform drift compounds this strongly, every day of the window
const STEADY_LINK = { bias: -1.153973, size: 2.189788, drift: 0.429365 };

// ── 3c. Launches ────────────────────────────────────────────────────────────────────────────────────────────────────
const LAUNCH_DAYS = 7; // at most this many active days, from a fresh start, makes a launch
const LAUNCH_RECENT_DAYS = 3; // days averaged into a launch's recent level
const LAUNCH_SIZE_PIVOT = 7; // ln(recent level + 1) is measured from this point
// The launch's log 30-day multiplier, fitted as a linear model on these terms.
const LAUNCH_MULTIPLIER = {
  bias: -0.124883,
  power: 0.372762, // staying power
  drift: 0.567838, // monthly platform drift
  size: -0.244461, // ln(recent level + 1) − pivot: big launches multiply less
  dayOne: 0.291964, // only one day of data so far
  offPeak: -1.251292, // ln((peak + 1) / (recent level + 1)): already fading from its peak
  powerByDrift: 0.249028, // staying power × monthly drift
};
const LAUNCH_LINK = { bias: -0.649749, size: 1.668475, drift: 1.400662 };

// ── Records ─────────────────────────────────────────────────────────────────────────────────────────────────────────
interface Game {
  id: string;
  visits: number;
  favorites: number;
  sessionMin: number;
  ageDays: number;
  daily: number[]; // oldest first, the snapshot's eve last
}

// Number(value), with NaN and 0 both replaced by the fallback.
function numberOr(value: unknown, fallback: number): number {
  const n = Number(value);
  return n ? n : fallback;
}

function toGame(raw: Record<string, unknown>): Game {
  const daily = Array.isArray(raw.daily_visits) ? raw.daily_visits.map((v) => Math.max(numberOr(v, 0), 0)) : [];
  return {
    id: String(raw.id),
    visits: numberOr(raw.visits, 0),
    favorites: numberOr(raw.favorites, 0),
    sessionMin: numberOr(raw.avg_session_min, 0),
    ageDays: numberOr(raw.days_since_release, 1),
    daily,
  };
}

function readSnapshot(text: string): Game[] {
  const body = text.charCodeAt(0) === 0xfeff ? text.slice(1) : text;
  const snapshot = JSON.parse(body);
  const records: unknown[] = Array.isArray(snapshot?.games) ? snapshot.games : [];
  return records
    .filter((r): r is Record<string, unknown> => r !== null && typeof r === 'object')
    .map(toGame);
}

// ── Numeric helpers ─────────────────────────────────────────────────────────────────────────────────────────────────
function clamp(x: number, limit: number): number {
  return Math.min(Math.max(x, -limit), limit);
}

function logistic(t: number): number {
  return 1 / (1 + Math.exp(-t));
}

function median(values: number[]): number {
  const sorted = values.slice().sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

function middleOfThree(a: number, b: number, c: number): number {
  return Math.max(Math.min(a, b), Math.min(Math.max(a, b), c));
}

function logScale(counts: number[]): number[] {
  return counts.map((c) => Math.log(c + 1));
}

// Least-squares line through the points (0, y0) … (n−1, y[n−1]): its slope, and its height over the last point.
// A single point has slope 0 and is its own height.
function fitLine(ys: number[]): { slope: number; end: number } {
  const n = ys.length;
  if (n < 2) return { slope: 0, end: ys[n - 1] };
  const centre = (n - 1) / 2;
  let mean = 0;
  for (const y of ys) mean += y;
  mean /= n;
  let cross = 0;
  ys.forEach((y, i) => {
    cross += (i - centre) * (y - mean);
  });
  const slope = cross / ((n * (n * n - 1)) / 12); // the denominator is Σ (i − centre)², in closed form
  return { slope, end: mean + slope * centre }; // the last point sits `centre` steps past the mean
}

// Log-slope of a whole daily list as given, leading zero days included.
function wholeSlope(daily: number[]): number {
  return daily.length < 2 ? 0 : fitLine(logScale(daily)).slope;
}

// ── 1. Trend reading ────────────────────────────────────────────────────────────────────────────────────────────────
interface Trend {
  active: number[]; // the counts from the first day with any visits up to the snapshot
  spiked: boolean; // a spike was cut out and the trend from before it carried forward
  level: number; // visits per day the trend puts on the last day
  slope: number; // growth per day on the log scale
}

// Position of the last spike in a run of active counts, or −1 when there is none. A day spikes when (count + 1) is
// more than SPIKE_RATIO times (the median of the three days before it + 1). The days after it that stay above twice
// that median (+2) are its fading tail; the scan picks up again three days past the tail, once a clean median exists.
function lastSpike(counts: number[]): number {
  let found = -1;
  let day = SPIKE_LOOKBACK;
  while (day < counts.length) {
    const base = middleOfThree(counts[day - 3], counts[day - 2], counts[day - 1]);
    if ((counts[day] + 1) / (base + 1) > SPIKE_RATIO) {
      found = day;
      let tail = day + 1;
      while (tail < counts.length && counts[tail] > 2 * base + 2) tail += 1;
      day = tail + SPIKE_LOOKBACK;
    } else {
      day += 1;
    }
  }
  return found;
}

// Level and slope of a daily series over its last `window` active days. When a spike shows up, the line is fitted to
// the `window` days before it instead, its slope is held within ±PRE_SPIKE_SLOPE_CAP, and it is extended to the last
// day: a single viral day neither passes for growth nor for the level the game will hold.
function readTrend(daily: number[], window: number): Trend {
  const firstLive = daily.findIndex((v) => v > 0);
  const active = firstLive < 0 ? [] : daily.slice(firstLive);
  if (active.length === 0) return { active, spiked: false, level: 0, slope: 0 };
  const spikeAt = lastSpike(active);
  if (spikeAt >= 0) {
    const before = fitLine(logScale(active.slice(Math.max(0, spikeAt - window), spikeAt)));
    const slope = clamp(before.slope, PRE_SPIKE_SLOPE_CAP);
    const logLevel = before.end + slope * (active.length - spikeAt);
    return { active, spiked: true, level: Math.exp(logLevel) - 1, slope };
  }
  const line = fitLine(logScale(active.slice(-window)));
  return { active, spiked: false, level: Math.exp(line.end) - 1, slope: line.slope };
}

// ── 2. Platform and week kind ───────────────────────────────────────────────────────────────────────────────────────
// The drift every game rides on: the median slope of the big games (VISIT_CAP visits and up), none of which can be named.
function platformDrift(games: Game[]): number {
  const slopes = games.filter((g) => g.visits >= VISIT_CAP).map((g) => wholeSlope(g.daily));
  return slopes.length === 0 ? 0 : median(slopes);
}

// The week index: the trimmed mean slope of the established games. A game active over the whole fortnight is read
// spike-aware; one with leading empty days is read plainly.
function weekIndex(games: Game[]): number {
  const slopes: number[] = [];
  for (const g of games) {
    if (g.ageDays < ESTABLISHED_AGE) continue;
    const trend = readTrend(g.daily, WEEK_WINDOW);
    slopes.push(trend.active.length >= WEEK_WINDOW ? trend.slope : wholeSlope(g.daily));
  }
  slopes.sort((a, b) => a - b);
  const cut = Math.floor(slopes.length * WEEK_TRIM);
  const core = slopes.length > 2 * cut ? slopes.slice(cut, slopes.length - cut) : slopes;
  if (core.length === 0) return 0;
  let total = 0;
  for (const s of core) total += s;
  return total / core.length;
}

function picksForWeek(index: number): number {
  for (const kind of WEEK_KINDS) if (index < kind.below) return kind.picks;
  return VIRAL_PICKS;
}

// ── 3. Odds of one eligible game ────────────────────────────────────────────────────────────────────────────────────
const LOG_FAV_TYPICAL = Math.log(FAV_TYPICAL);
const LOG_SESSION_TYPICAL = Math.log(SESSION_TYPICAL);
const LOG_HORIZON_DAYS = Math.log(HORIZON_DAYS);

// Staying power: how far the favourite share and the session length sit above an ordinary game's, on a log scale.
function stayingPower(g: Game): number {
  const favShare = g.visits > 0 ? g.favorites / g.visits : 0;
  const favTerm = Math.log(favShare + FAV_SMOOTHING) - LOG_FAV_TYPICAL;
  const sessionTerm = Math.log(Math.max(g.sessionMin, SESSION_FLOOR)) - LOG_SESSION_TYPICAL;
  return favTerm + SESSION_WEIGHT * sessionTerm;
}

// Logistic link from a projected visit total (today's plus the window's) to a breakout probability.
function linkOdds(link: typeof STEADY_LINK, projected: number, monthDrift: number): number {
  const z = Math.log((projected + 1) / BREAKOUT_LINE);
  return logistic(link.bias + link.size * z + link.drift * monthDrift);
}

// A launch has too little history for a slope: its window is its recent level times a fitted multiplier.
function launchOdds(g: Game, trend: Trend, power: number, monthDrift: number): number {
  const recent = trend.active.slice(-LAUNCH_RECENT_DAYS);
  let recentSum = 0;
  for (const v of recent) recentSum += v;
  const recentLevel = recentSum / recent.length;
  const peak = Math.max(...trend.active);
  const w = LAUNCH_MULTIPLIER;
  const logMultiplier =
    w.bias +
    w.power * power +
    w.drift * monthDrift +
    w.size * (Math.log(recentLevel + 1) - LAUNCH_SIZE_PIVOT) +
    (trend.active.length === 1 ? w.dayOne : 0) +
    w.offPeak * Math.log((peak + 1) / (recentLevel + 1)) +
    w.powerByDrift * (power * monthDrift);
  const projected = g.visits + FORECAST_DAYS * recentLevel * Math.exp(logMultiplier);
  return linkOdds(LAUNCH_LINK, projected, monthDrift);
}

// A steady game keeps its own growth (beyond the drift) for a horizon that grows with its staying power, then holds;
// the platform drift compounds on top for the whole window.
function steadyOdds(g: Game, trend: Trend, power: number, drift: number, monthDrift: number): number {
  const horizon = Math.exp(LOG_HORIZON_DAYS + HORIZON_PER_POWER * power);
  const ownGrowth = clamp(trend.slope - drift, OWN_GROWTH_CAP);
  let factor = 0; // the window's visits in units of today's level
  for (let day = 1; day <= FORECAST_DAYS; day += 1) {
    factor += Math.exp(OWN_GROWTH_WEIGHT * ownGrowth * Math.min(day, horizon) + DRIFT_WEIGHT * drift * day);
  }
  return linkOdds(STEADY_LINK, g.visits + trend.level * factor, monthDrift);
}

function breakoutOdds(g: Game, drift: number): number {
  const trend = readTrend(g.daily, GAME_WINDOW);
  const activeDays = trend.active.length;
  if (activeDays === 0) return 0;
  const power = stayingPower(g);
  const monthDrift = drift * FORECAST_DAYS;
  const freshStart = activeDays < g.daily.length || g.ageDays <= LAUNCH_DAYS;
  return activeDays <= LAUNCH_DAYS && !trend.spiked && freshStart
    ? launchOdds(g, trend, power, monthDrift)
    : steadyOdds(g, trend, power, drift, monthDrift);
}

// ── The shortlist ───────────────────────────────────────────────────────────────────────────────────────────────────
interface Candidate {
  id: string;
  odds: number;
  order: number; // position among the eligible games, as listed in the snapshot
}

// Likeliest first; equal odds (or odds that cannot be compared) keep the snapshot's order.
function byOddsThenOrder(a: Candidate, b: Candidate): number {
  const gap = b.odds - a.odds;
  return gap > 0 || gap < 0 ? gap : a.order - b.order;
}

function shortlist(games: Game[]): string[] {
  const drift = platformDrift(games);
  const picks = picksForWeek(weekIndex(games));
  if (picks === 0) return [];
  const candidates: Candidate[] = [];
  for (const g of games) {
    if (g.visits < VISIT_CAP) candidates.push({ id: g.id, odds: breakoutOdds(g, drift), order: candidates.length });
  }
  candidates.sort(byOddsThenOrder);
  return candidates.slice(0, picks).map((c) => c.id);
}

// ── Driver ──────────────────────────────────────────────────────────────────────────────────────────────────────────
function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR || '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR || '/output';
  mkdirSync(outputDir, { recursive: true });
  const cases = readdirSync(inputDir)
    .filter((name) => name.endsWith('.in'))
    .sort();
  for (const name of cases) {
    let ranked: string[];
    try {
      ranked = shortlist(readSnapshot(readFileSync(join(inputDir, name), 'utf8')));
    } catch {
      ranked = []; // an empty list is always a legal answer
    }
    writeFileSync(join(outputDir, `${name.slice(0, -'.in'.length)}.out`), `${JSON.stringify({ ranked })}\n`);
  }
}

main();

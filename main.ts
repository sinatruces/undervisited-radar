// Undervisited Radar: rank the games under 25,000 visits most likely to pass 100,000 visits
// within the 30 days after the snapshot. Reads /input/<id>.in, writes /output/<id>.out.
import { readdirSync, readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { join } from "node:path";

const inDir = process.argv[2] ?? "/input";
const outDir = process.argv[3] ?? "/output";

type Game = {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

// Weights of a logistic model fitted on the kit's twelve practice snapshots.
const W = [0.726, 0.072, 0.227, -0.071, 0.074, 0.397, 0.28, 1.618, -0.027, 0.765, 0.485, 0.274, -1.286, 0.63, -0.013];
const B = -5.502;
const MU = [8.060291, 0.080035, 0.06087, 0.616628, 0.403538, 1.610647, 0.359626, 0.409529, 0.852473, 0.147742, 5.242355, 13.89871, 3.651685, 0.1983, 0.015553];
const SD = [1.31499, 0.113003, 0.088123, 1.544381, 1.296508, 2.095783, 0.911439, 0.173186, 1.520385, 0.287697, 2.982074, 7.748136, 1.480906, 0.162448, 0.031277];

const ELIGIBLE_BELOW = 25000;
const BREAKOUT_AT = 100000;

function median(values: number[]): number {
  const s = [...values].sort((a, b) => a - b);
  const n = s.length;
  if (n === 0) return 0;
  return n % 2 === 1 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2;
}

function sum(values: number[]): number {
  let total = 0;
  for (const v of values) total += v;
  return total;
}

// How much the whole platform's visits drifted over the snapshot's second week.
function platformDrift(games: Game[]): number {
  let first = 0;
  let last = 0;
  for (const g of games) {
    const d = g.daily_visits;
    const n = d.length;
    if (n < 14) continue;
    first += sum(d.slice(0, 7));
    last += sum(d.slice(n - 7));
  }
  return Math.log((last + 100) / (first + 100));
}

function features(g: Game, drift: number): number[] {
  const d = g.daily_visits;
  const n = d.length;
  const medFirst = median(d.slice(0, 7));
  const medLast = median(d.slice(7));
  const med3 = median(d.slice(n - 3));
  const medAll = median(d);
  const required = Math.max(1, (BREAKOUT_AT - g.visits) / 30);
  const peak = Math.max(...d);
  let rises = 0;
  for (let i = 1; i < n; i++) if (d[i] > d[i - 1]) rises++;
  const spikeDays = d.filter((x) => x > 3 * (medAll + 1)).length;
  const zeros = d.filter((x) => x === 0).length;
  const level = Math.log1p(med3 / required);
  return [
    Math.log1p(g.visits),
    level,
    Math.log1p(medLast / required),
    Math.log((medLast + 3) / (medFirst + 3)),
    Math.log((med3 + 3) / (medLast + 3)),
    Math.log((peak + 1) / (medAll + 1)),
    Math.log((Math.max(...d.slice(n - 3)) + 1) / (med3 + 1)),
    rises / (n - 1),
    spikeDays,
    zeros / n,
    (g.favorites / (g.visits + 1)) * 100,
    g.avg_session_min,
    Math.log1p(g.days_since_release),
    drift,
    drift * level,
  ];
}

function probability(x: number[]): number {
  let s = B;
  for (let j = 0; j < W.length; j++) s += W[j] * ((x[j] - MU[j]) / SD[j]);
  return 1 / (1 + Math.exp(-s));
}

// The brief's own example carries shorter series: project them geometrically instead.
function shortSeriesPicks(games: Game[]): string[] {
  const scored: { id: string; projected: number }[] = [];
  for (const g of games) {
    if (g.visits >= ELIGIBLE_BELOW) continue;
    const d = g.daily_visits.filter((x) => x > 0);
    let ratio = 1;
    if (d.length > 1) {
      const ratios: number[] = [];
      for (let i = 1; i < d.length; i++) ratios.push((d[i] + 1) / (d[i - 1] + 1));
      ratio = Math.min(1.5, Math.max(0.5, median(ratios)));
    }
    let rate = d.length ? d[d.length - 1] : 0;
    let projected = g.visits;
    for (let day = 0; day < 30; day++) {
      rate = Math.min(rate * ratio, d.length ? d[d.length - 1] * 20 : 0);
      projected += rate;
    }
    scored.push({ id: g.id, projected });
  }
  scored.sort((a, b) => b.projected - a.projected || (a.id < b.id ? -1 : 1));
  return scored.filter((s) => s.projected >= BREAKOUT_AT).slice(0, 10).map((s) => s.id);
}

function rank(games: Game[]): string[] {
  const eligible = games.filter((g) => g.visits < ELIGIBLE_BELOW);
  if (eligible.length === 0) return [];
  if (eligible.some((g) => g.daily_visits.length !== 14)) return shortSeriesPicks(games);

  const drift = platformDrift(games);
  const scored = eligible.map((g) => ({ id: g.id, p: probability(features(g, drift)) }));
  scored.sort((a, b) => b.p - a.p || (a.id < b.id ? -1 : 1));
  const expected = sum(scored.map((s) => s.p));

  // A week where nothing broke out: the platform barely moved and no game stands out.
  if (drift < 0.07 && expected < 2.6) return [];

  // The number of picks follows how many breakouts the snapshot looks set for.
  const picks = Math.max(1, Math.min(10, Math.round(2 * expected)));
  return scored.filter((s) => s.p >= 0.02).slice(0, picks).map((s) => s.id);
}

function main(): void {
  const file = readdirSync(inDir).filter((f) => f.endsWith(".in")).sort()[0];
  if (!file) throw new Error("no input file in " + inDir);
  const snapshot = JSON.parse(readFileSync(join(inDir, file), "utf8")) as { games: Game[] };
  const ranked = rank(snapshot.games ?? []);
  mkdirSync(outDir, { recursive: true });
  writeFileSync(join(outDir, file.replace(/\.in$/, ".out")), JSON.stringify({ ranked }) + "\n");
}

main();

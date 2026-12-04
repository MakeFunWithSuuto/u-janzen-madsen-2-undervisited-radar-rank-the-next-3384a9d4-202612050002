import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

interface Game {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
}

const W = [
  1.3664, 0.4257, 0.0006, -0.0571, 0.1933, 0.1916, -0.1379, -0.0908,
  0.1946, 0.4468, 0.0334, 0.0055, 0.0876, 0.1064, -0.0378, 0.1803,
  0.1185, 0.0363, 0.2667, 0.0128, 0.0286, 0.3242, -0.1609,
];
const SIGMA = 0.5876;

function median(arr: number[]): number {
  const s = arr.slice().sort((a, b) => a - b);
  const m = s.length;
  return m === 0 ? 0 : m % 2 ? s[(m - 1) >> 1] : 0.5 * (s[(m >> 1) - 1] + s[m >> 1]);
}

function erf(x: number): number {
  const sign = x < 0 ? -1 : 1;
  const ax = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * ax);
  const y = 1 - (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t) * Math.exp(-ax * ax);
  return sign * y;
}

function normCdf(x: number): number {
  return 0.5 * (1 + erf(x / Math.SQRT2));
}

function projLogSum(logV0: number, rate: number, days = 30): number {
  const r = Math.max(-0.2, Math.min(0.25, rate));
  if (Math.abs(r) < 1e-4) return logV0 + Math.log(days);
  if (r > 0) return logV0 + r + Math.log(Math.expm1(r * days) / Math.expm1(r));
  return logV0 + r + Math.log((1 - Math.exp(r * days)) / (1 - Math.exp(r)));
}

function theilSenSlope(ys: number[]): number {
  const m = ys.length;
  if (m < 2) return 0;
  const ps: number[] = [];
  for (let i = 0; i < m; i++) {
    for (let j = i + 1; j < m; j++) ps.push((ys[j] - ys[i]) / (j - i));
  }
  return median(ps);
}

function scoreGame(g: Game, platSlope: number): number {
  const dv = Array.isArray(g.daily_visits) ? g.daily_visits : [];
  let s = 0;
  while (s < dv.length && dv[s] <= 0) s++;
  const active = dv.slice(s);
  const m = active.length;
  const ys = m > 0 ? active.map((v) => Math.log(Math.max(0, v) + 1)) : [0];

  let maxJump = 0;
  let spikeIdx = -1;
  for (let t = 1; t < m; t++) {
    const jump = ys[t] - ys[t - 1];
    if (jump > maxJump) {
      maxJump = jump;
      if (jump > 1.35) spikeIdx = t;
    }
  }
  const isSpiker = spikeIdx >= 0 ? 1 : 0;
  const cleanYs = spikeIdx >= 2 ? ys.slice(0, spikeIdx) : ys;
  const cm = cleanYs.length;

  let tsSlope = 0;
  let effSlope = 0;
  let tsEnd = cleanYs[0];
  let recSlope = 0;

  if (cm >= 2) {
    tsSlope = theilSenSlope(cleanYs);
    tsEnd = median(cleanYs.map((y, i) => y + tsSlope * (cm - 1 - i))) + tsSlope * (m - cm);
    recSlope = cm >= 6 ? (median(cleanYs.slice(-3)) - median(cleanYs.slice(-6, -3))) / 3 : tsSlope;
    const shrink = Math.min(1, Math.max(0, (cm - 2) / 8));
    effSlope = tsSlope * shrink;
  }

  const vis = g.visits;
  const favR = g.favorites / Math.max(1, vis);
  const logFav = Math.log(favR + 0.005);
  const logSes = Math.log(g.avg_session_min + 1);
  const age = g.days_since_release;
  const isYoung = age <= 5 ? 1 : 0;

  const f = [
    1,
    tsEnd,
    effSlope,
    Math.max(0, effSlope),
    recSlope,
    maxJump,
    isSpiker,
    projLogSum(tsEnd, effSlope),
    projLogSum(tsEnd, 0.65 * effSlope),
    projLogSum(tsEnd, 0.7 * effSlope + 0.5 * platSlope),
    Math.log(vis + 1),
    favR,
    logFav,
    logSes,
    Math.log(age + 1),
    age <= 3 ? 1 : 0,
    isYoung,
    platSlope,
    effSlope * logSes,
    effSlope * favR,
    isYoung * logFav,
    isYoung * logSes,
    isYoung * tsEnd,
  ];

  let mu = 0;
  for (let i = 0; i < W.length; i++) mu += W[i] * f[i];
  const need = Math.log(Math.max(1, 100000 - vis));
  return normCdf((mu - need) / SIGMA);
}

function solveSnapshot(data: { games: Game[] }): string[] {
  const games = data.games || [];
  const estab = games.filter((g) => g.visits >= 25000);
  const elig = games.filter((g) => g.visits < 25000);
  if (elig.length === 0) return [];

  const estabSlopes = estab.map((g) => theilSenSlope(g.daily_visits.map((v) => Math.log(v + 1))));
  const platSlope = estabSlopes.length > 0 ? median(estabSlopes) : 0;

  if (estab.length >= 10 && platSlope < -0.017) return [];

  const scored = elig.map((g) => ({ id: g.id, p: scoreGame(g, platSlope) }));
  scored.sort((a, b) => (b.p !== a.p ? b.p - a.p : a.id < b.id ? -1 : a.id > b.id ? 1 : 0));

  const maxK = Math.min(10, scored.length);
  if (estab.length >= 10 && platSlope > 0.012) {
    return scored.slice(0, maxK).map((x) => x.id);
  }

  const sumP = scored.reduce((acc, x) => acc + x.p, 0);
  const expT = Math.max(1.5, Math.min(10, sumP));
  let bestK = 1;
  let bestEv = -1;
  for (let k = 1; k <= maxK; k++) {
    let egain = 0;
    for (let i = 0; i < k; i++) egain += scored[i].p / Math.log2(i + 2);
    const nEff = Math.max(k, Math.round(expT));
    let ideal = 0;
    for (let i = 0; i < Math.max(1, nEff); i++) ideal += 1 / Math.log2(i + 2);
    const ev = egain / ideal;
    if (ev > bestEv) {
      bestEv = ev;
      bestK = k;
    }
  }
  return scored.slice(0, bestK).map((x) => x.id);
}

mkdirSync('/output', { recursive: true });
for (const file of readdirSync('/input').sort()) {
  if (!file.endsWith('.in')) continue;
  const id = file.slice(0, -3);
  const data = JSON.parse(readFileSync(join('/input', file), 'utf8'));
  const ranked = solveSnapshot(data);
  writeFileSync(join('/output', `${id}.out`), JSON.stringify({ ranked }) + '\n', 'utf8');
}

// Undervisited Radar — rank the eligible Roblox games most likely to pass
// 100,000 total visits within 30 days of the snapshot.
//
// Reads the single .in file in the input dir, scores every eligible game
// (visits < 25000) with a 100-tree gradient-boosting ensemble fitted on the
// 12 public practice snapshots, picks a list length by exact expected DCG,
// and writes {"ranked": [...]} to the output dir.
//
// Run with no arguments:  node main.ts
//   MAKEFUN_INPUT_DIR  (default /input)   — dir holding the one <id>.in
//   MAKEFUN_OUTPUT_DIR (default /output)  — dir for the <id>.out answer
//   MAKEFUN_BOT_DIR    (default .)        — repo root, where model.json is
// Node builtins only, no network, fully deterministic (no randomness).
import * as fs from "node:fs";
import * as path from "node:path";

const ELIGIBLE_MAX_VISITS = 25000;
const BREAKOUT_VISITS = 100000;
const MAX_PICKS = 10;

// ---------------------------------------------------------------- utilities

function median(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1
    ? sorted[mid]
    : (sorted[mid - 1] + sorted[mid]) / 2;
}

function mean(values: number[]): number {
  if (values.length === 0) return 0;
  return values.reduce((a, b) => a + b, 0) / values.length;
}

/** OLS slope of ln(v+1) on the day index 0..n-1; 0 when n < 2. */
function logSlope(values: number[]): number {
  const n = values.length;
  if (n < 2) return 0;
  const xs: number[] = [];
  const ys: number[] = [];
  for (let i = 0; i < n; i++) {
    xs.push(i);
    ys.push(Math.log(values[i] + 1));
  }
  const xMean = mean(xs);
  const yMean = mean(ys);
  let num = 0;
  let den = 0;
  for (let i = 0; i < n; i++) {
    num += (xs[i] - xMean) * (ys[i] - yMean);
    den += (xs[i] - xMean) * (xs[i] - xMean);
  }
  return den === 0 ? 0 : num / den;
}

function clamp(value: number, low: number, high: number): number {
  return value < low ? low : value > high ? high : value;
}

// ------------------------------------------------------------------- features

interface Game {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
}

interface SnapshotContext {
  snapLevel: number;
  fracFast: number;
  medianSlope: number;
}

function snapshotContext(games: Game[]): SnapshotContext {
  const eligible = games.filter((g) => g.visits < ELIGIBLE_MAX_VISITS);
  const ineligible = games.filter((g) => g.visits >= ELIGIBLE_MAX_VISITS);
  const snapLevel = median(ineligible.map((g) => logSlope(g.daily_visits)));
  const slopes = eligible.map((g) => {
    const d = g.daily_visits;
    let first = -1;
    for (let i = 0; i < d.length; i++) {
      if (d[i] > 0) {
        first = i;
        break;
      }
    }
    return logSlope(first >= 0 ? d.slice(first) : []);
  });
  const fracFast =
    slopes.length === 0 ? 0 : slopes.filter((s) => s > 0.1).length / slopes.length;
  return { snapLevel, fracFast, medianSlope: median(slopes) };
}

function projectedTotal(visits: number, lastK: number, growth: number): number {
  let total = 0;
  let level = lastK;
  for (let t = 0; t < 30; t++) {
    level *= 1 + growth;
    total += level;
  }
  return visits + total;
}

/** The 27 features, in the fixed order the fitted model expects. */
function gameFeatures(game: Game, ctx: SnapshotContext): number[] {
  const d = game.daily_visits;
  const visits = game.visits;
  const fav = game.favorites / Math.max(1, visits);
  const sess = game.avg_session_min;
  const age = game.days_since_release;

  let first = -1;
  for (let i = 0; i < d.length; i++) {
    if (d[i] > 0) {
      first = i;
      break;
    }
  }
  const suffix = first >= 0 ? d.slice(first) : [];
  const hist = d.filter((v) => v > 0).length;
  const last3 = mean(d.slice(-3));
  const lastK = suffix.length === 0 ? 0 : mean(suffix.slice(-3));
  const firstK = suffix.length === 0 ? 0 : mean(suffix.slice(0, 3));
  const med = median(suffix);
  const need = (BREAKOUT_VISITS - visits) / 30;

  const slope = logSlope(suffix);
  const cap = Math.max(3 * med, med + 50);
  const slopeW = logSlope(suffix.map((v) => Math.min(v, cap)));
  const slopeLast3 = suffix.length >= 3 ? logSlope(suffix.slice(-3)) : slope;

  const prevMean = d.length >= 4 ? mean(d.slice(-4, -1)) : d.length === 0 ? 0 : d[d.length - 1];
  const lastDay = d.length === 0 ? 0 : d[d.length - 1];

  let cv = 0;
  let topShare = 0;
  if (suffix.length > 0) {
    const sMean = mean(suffix);
    if (suffix.length > 1 && sMean > 0) {
      const variance =
        suffix.reduce((acc, v) => acc + (v - sMean) * (v - sMean), 0) / suffix.length;
      cv = Math.sqrt(variance) / sMean;
    }
    const sSum = suffix.reduce((a, b) => a + b, 0);
    topShare = sSum > 0 ? Math.max(...suffix) / sSum : 0;
  }

  const g1 = clamp(slopeW, -0.05, 0.3);
  const g2 = clamp(0.5 * slopeW, -0.05, 0.3);
  const proj1 = projectedTotal(visits, lastK, g1);
  const proj2 = projectedTotal(visits, lastK, g2);
  const proj0 = projectedTotal(visits, lastK, 0);

  const young = hist <= 3 ? 1 : 0;
  return [
    1.0,
    Math.log1p(visits),
    Math.log1p(last3),
    Math.log1p(lastK),
    slope,
    slopeW,
    slopeLast3,
    Math.log((lastK + 1) / (firstK + 1)),
    Math.log((need + 1) / (last3 + 1)),
    age > 0 ? Math.log(age) : 0,
    hist / 14,
    fav * 10,
    sess / 10,
    cv,
    topShare,
    Math.log((lastDay + 1) / (prevMean + 1)),
    ctx.snapLevel,
    slope * fav * 10,
    slope * sess / 10,
    young * fav * 10,
    young * sess / 10,
    Math.log(Math.max(1, proj1)),
    Math.log(Math.max(1, proj2)),
    Math.log(Math.max(1, proj0)),
    slopeW,
    ctx.fracFast,
    ctx.medianSlope,
  ];
}

// --------------------------------------------------------------------- model

type TreeNode = [
  feature: number,
  threshold: number,
  left: number,
  right: number,
  value: number,
  missingGoesLeft: boolean,
  isLeaf: boolean,
];

interface Model {
  init: number;
  trees: TreeNode[][];
}

function loadModel(botDir: string): Model {
  const text = fs.readFileSync(path.join(botDir, "model.json"), "utf8");
  const lines = text.split("\n").filter((line) => line.length > 0);
  // Line 1 is {"init": <baseline>}; the 100 lines after it are the trees.
  if (lines.length !== 101) {
    throw new Error(`model.json: expected 101 lines, found ${lines.length}`);
  }
  const init = (JSON.parse(lines[0]) as { init: number }).init;
  const trees = lines.slice(1).map((line) => JSON.parse(line) as TreeNode[]);
  for (const tree of trees) {
    if (tree.length === 0) throw new Error("model.json: empty tree");
  }
  return { init, trees };
}

function predictProbability(model: Model, features: number[]): number {
  let raw = model.init;
  for (const tree of model.trees) {
    let idx = 0;
    for (;;) {
      const node = tree[idx];
      if (node[6]) {
        raw += node[4];
        break;
      }
      idx = features[node[0]] <= node[1] ? node[2] : node[3];
    }
  }
  // Stable sigmoid.
  if (raw >= 0) {
    const z = Math.exp(-raw);
    return 1 / (1 + z);
  }
  const z = Math.exp(raw);
  return z / (1 + z);
}

// ------------------------------------------------------------- list length

const RANK_WEIGHTS = Array.from(
  { length: MAX_PICKS },
  (_, i) => 1 / Math.log2(i + 2),
);
const WEIGHT_PREFIX = [0];
for (const w of RANK_WEIGHTS) WEIGHT_PREFIX.push(WEIGHT_PREFIX[WEIGHT_PREFIX.length - 1] + w);

/**
 * Choose the list length k (0..10) with the highest expected DCG, where
 * each eligible game breaks out independently with its probability.
 *
 * Evaluated exactly rather than by Monte-Carlo sampling: only the top-10
 * ranked games can earn DCG, so enumerate their 2^10 breakout subsets and
 * convolve them with the Poisson-binomial distribution of the breakout
 * count among the remaining games. Sampling the same expectation would
 * leave near-ties — the common case when the top probability is near 0.5,
 * as in the worked example, where a 4000-draw Monte-Carlo picks the wrong
 * k on about a third of seeds — to chance. The exact value is the limit
 * of that Monte-Carlo as the sample count grows, so the decision rule is
 * unchanged; only its variance is gone. Ties keep the smallest k.
 */
function chooseK(rankedProbs: number[]): number {
  const m = Math.min(MAX_PICKS, rankedProbs.length);
  // Distribution of the breakout count among games ranked below the top 10.
  let dist = [1];
  for (let j = m; j < rankedProbs.length; j++) {
    const p = rankedProbs[j];
    const next = new Array<number>(dist.length + 1).fill(0);
    for (let b = 0; b < dist.length; b++) {
      next[b] += dist[b] * (1 - p);
      next[b + 1] += dist[b] * p;
    }
    dist = next;
  }
  const totals = new Array<number>(MAX_PICKS + 1).fill(0);
  for (let mask = 0; mask < 1 << m; mask++) {
    // Probability of this top-10 breakout subset, its breakout count, and
    // the earned DCG weight at each prefix length.
    let subsetProb = 1;
    let inCount = 0;
    const earnedPrefix = [0];
    for (let j = 0; j < m; j++) {
      const hit = (mask & (1 << j)) !== 0;
      subsetProb *= hit ? rankedProbs[j] : 1 - rankedProbs[j];
      if (hit) inCount++;
      earnedPrefix.push(earnedPrefix[j] + (hit ? RANK_WEIGHTS[j] : 0));
    }
    if (subsetProb === 0) continue;
    for (let b = 0; b < dist.length; b++) {
      const pB = dist[b];
      if (pB === 0) continue;
      const totalBreakouts = inCount + b;
      const weight = subsetProb * pB;
      // k = 0: the empty list scores 1 iff nothing broke out.
      if (totalBreakouts === 0) totals[0] += weight;
      for (let k = 1; k <= MAX_PICKS; k++) {
        const denomN = Math.max(k, Math.min(totalBreakouts, MAX_PICKS));
        totals[k] +=
          (weight * earnedPrefix[Math.min(k, m)]) / WEIGHT_PREFIX[denomN];
      }
    }
  }
  let bestK = 0;
  let bestMean = totals[0];
  for (let k = 1; k <= MAX_PICKS; k++) {
    if (totals[k] > bestMean) {
      bestMean = totals[k];
      bestK = k;
    }
  }
  return bestK;
}

// ---------------------------------------------------------------------- main

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? "/input";
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
  const botDir = process.env.MAKEFUN_BOT_DIR ?? ".";

  const inputFiles = fs
    .readdirSync(inputDir)
    .filter((name) => name.endsWith(".in"))
    .sort();
  if (inputFiles.length === 0) {
    throw new Error(`no .in file found in ${inputDir}`);
  }
  const inputName = inputFiles[0];
  const caseId = inputName.slice(0, -".in".length);
  const snapshot = JSON.parse(
    fs.readFileSync(path.join(inputDir, inputName), "utf8"),
  ) as { games: Game[] };
  const games = snapshot.games ?? [];

  const model = loadModel(botDir);
  const ctx = snapshotContext(games);

  const scored: { id: string; prob: number }[] = [];
  for (const game of games) {
    if (game.visits >= ELIGIBLE_MAX_VISITS) continue;
    const prob = predictProbability(model, gameFeatures(game, ctx));
    scored.push({ id: game.id, prob });
  }
  scored.sort((a, b) => b.prob - a.prob || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));

  let ranked: string[] = [];
  const topProb = scored.length === 0 ? 0 : scored[0].prob;
  if (!(ctx.snapLevel < -0.018 || topProb < 0.25)) {
    const k = chooseK(scored.map((s) => s.prob));
    ranked = scored.slice(0, k).map((s) => s.id);
  }

  fs.mkdirSync(outputDir, { recursive: true });
  fs.writeFileSync(
    path.join(outputDir, `${caseId}.out`),
    JSON.stringify({ ranked }) + "\n",
    "utf8",
  );
}

main();

# Undervisited Radar

Entry for make.fun's
[Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
bounty ($500 USDC).

## What it does

The program reads one JSON snapshot of Roblox game records
(`{snapshot_date, games: [...]}`) and writes a ranked list of at most 10
game ids it expects to pass 100,000 total visits within 30 days of the
snapshot. Only games under 25,000 total visits are eligible. An empty list
is a valid answer — it is the right call in a week where nothing breaks out.

## How it works

Each eligible game is scored by a gradient-boosting classifier
(`HistGradientBoostingClassifier`, 100 trees, depth 3) fitted on the 12
public practice snapshots shipped with the competition kit. The classifier
uses 27 features per game:

- level and momentum: log visits, recent daily visits, and the log-linear
  slope of daily visits *after launch* (leading zeros before release are
  dropped), plus a winsorized slope that caps single spike days;
- staying power: favourites share and average session length, including
  their interaction with the slope and a special term for very new launches
  (3 or fewer days of history), where the slope is meaningless;
- the gap to the 100k target under three growth scenarios (winsorized
  slope, half of it, and flat), projected 30 days out;
- week context: the median slope of the established (ineligible) games,
  which reveals whether the week is viral, normal, quiet, or dead, and the
  share and median slope of eligible games.

The list length (0–10) is chosen by expected DCG: each game is treated as
breaking out independently with its predicted probability, and the length
with the highest expected score wins. The expectation is evaluated exactly
(enumerating the top-10 breakout subsets against the Poisson-binomial
distribution of the rest), so the choice is deterministic. Finally, an
empty list is forced when the established games are falling fast
(median slope below −0.018) or the best game's probability is under 0.25.

## Files

- `main.ts` — the entrypoint (Node 22, no dependencies, no network).
  Reads the single `.in` file from `MAKEFUN_INPUT_DIR` (default `/input`),
  writes `<id>.out` to `MAKEFUN_OUTPUT_DIR` (default `/output`), and loads
  the model from `model.json` beside it (`MAKEFUN_BOT_DIR`, default `.`).
- `train.py` — fits the classifier on the kit's practice snapshots and
  exports `model.json`. Needs scikit-learn.
- `model.json` — the fitted ensemble: one line holding the baseline value,
  then one line per tree (100 trees).
- `README.md` — this file.
- `LICENSE` — MIT.

## Local check

With the kit unpacked, for each public case (`ex1`, `p01`–`p12`):

```sh
mkdir -p /tmp/in /tmp/out
cp <kit>/examples/input/<case>.in /tmp/in/
MAKEFUN_INPUT_DIR=/tmp/in MAKEFUN_OUTPUT_DIR=/tmp/out \
  MAKEFUN_BOT_DIR=. node main.ts
node <kit>/examples/reference/checker/pack/main.ts \
  <kit>/examples/input/<case>.in <kit>/examples/reference/<case>.out \
  /tmp/out/<case>.out
```

Verified scores with the kit checker (bar 0.4 for p01–p12, bar 1 for ex1):

| case | score | case | score | case | score |
| ---- | ----- | ---- | ----- | ---- | ----- |
| ex1  | 1.000 | p05  | 0.832 | p09  | 1.000 |
| p01  | 0.613 | p06  | 0.863 | p10  | 1.000 |
| p02  | 1.000 | p07  | 0.936 | p11  | 1.000 |
| p03  | 1.000 | p08  | 0.934 | p12  | 1.000 |
| p04  | 0.611 |      |       |      |       |

All 13 public cases pass. The empty-list rule fires exactly on the three
no-breakout weeks (p10–p12) and nowhere else; ex1 outputs exactly
`{"ranked":["g114"]}`. Every case runs in 0.17–0.41 s (cap 2 s), and
repeated runs are byte-identical.

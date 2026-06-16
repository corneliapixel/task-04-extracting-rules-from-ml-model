import React, { useState, useMemo, useRef, useEffect } from "react";

// ============================================================================
//  RULE-EXTRACTION PLAYGROUND
//  A working demo of three ways to pull human-readable IF-THEN rules out of a
//  trained "black box" classifier:
//    1. Global decision-tree surrogate  (mimic the model, read rules off paths)
//    2. Greedy decision-set rule miner   (sequential covering)
//    3. Local anchors                    (high-precision rule for one point)
//  Everything runs in the browser on a synthetic 2-feature dataset so the
//  decision regions can be drawn.
// ============================================================================

// ---------- deterministic PRNG so demos are reproducible -------------------
function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ---------- the "true" hidden function the black box learns ----------------
// Two interlocking blobs + a diagonal band: non-linear, so a single rule
// cannot capture it -- which is the whole point.
function trueLabel(x1, x2) {
  const inBand = Math.abs(x1 - x2) < 0.18;
  const blob = (x1 - 0.3) ** 2 + (x2 - 0.7) ** 2 < 0.045;
  const blob2 = (x1 - 0.75) ** 2 + (x2 - 0.3) ** 2 < 0.05;
  return inBand || blob || blob2 ? 1 : 0;
}

function makeData(n, noise, seed) {
  const rng = mulberry32(seed);
  const pts = [];
  for (let i = 0; i < n; i++) {
    const x1 = rng(), x2 = rng();
    let y = trueLabel(x1, x2);
    if (rng() < noise) y = 1 - y; // label noise
    pts.push({ x1, x2, y });
  }
  return pts;
}

// ---------- the BLACK BOX: a k-NN classifier (stand-in for any opaque model)
// We treat its predictions as ground truth that the rule methods must mimic.
function makeBlackBox(data, k = 15) {
  return function predict(x1, x2) {
    let nbrs = data
      .map((p) => ({ d: (p.x1 - x1) ** 2 + (p.x2 - x2) ** 2, y: p.y }))
      .sort((a, b) => a.d - b.d)
      .slice(0, k);
    const s = nbrs.reduce((acc, p) => acc + p.y, 0);
    return s >= k / 2 ? 1 : 0;
  };
}

// ===========================================================================
//  METHOD 1 -- DECISION TREE SURROGATE (CART, Gini impurity)
// ===========================================================================
function gini(counts, total) {
  if (total === 0) return 0;
  const p0 = counts[0] / total, p1 = counts[1] / total;
  return 1 - p0 * p0 - p1 * p1;
}

function buildTree(rows, depth, maxDepth, minLeaf) {
  const counts = [0, 0];
  rows.forEach((r) => counts[r.label]++);
  const total = rows.length;
  const majority = counts[1] >= counts[0] ? 1 : 0;
  const node = { isLeaf: true, prediction: majority, n: total, counts };

  if (depth >= maxDepth || total < 2 * minLeaf || counts[majority] === total)
    return node;

  let best = null;
  const parentGini = gini(counts, total);
  for (const feat of ["x1", "x2"]) {
    const sorted = [...rows].sort((a, b) => a[feat] - b[feat]);
    for (let i = minLeaf; i <= total - minLeaf; i++) {
      if (sorted[i][feat] === sorted[i - 1][feat]) continue;
      const thr = (sorted[i][feat] + sorted[i - 1][feat]) / 2;
      const L = sorted.slice(0, i), R = sorted.slice(i);
      const cL = [0, 0], cR = [0, 0];
      L.forEach((r) => cL[r.label]++); R.forEach((r) => cR[r.label]++);
      const g = (L.length * gini(cL, L.length) + R.length * gini(cR, R.length)) / total;
      const gain = parentGini - g;
      if (!best || gain > best.gain) best = { gain, feat, thr, L, R };
    }
  }
  if (!best || best.gain <= 1e-9) return node;

  return {
    isLeaf: false,
    feat: best.feat,
    thr: best.thr,
    n: total,
    left: buildTree(best.L, depth + 1, maxDepth, minLeaf),
    right: buildTree(best.R, depth + 1, maxDepth, minLeaf),
  };
}

// walk every root->leaf path and emit a rule
function treeToRules(node, conds = []) {
  if (node.isLeaf) {
    const support = node.n;
    const purity = node.counts[node.prediction] / support;
    return [{ conds: [...conds], pred: node.prediction, support, purity }];
  }
  const f = node.feat;
  return [
    ...treeToRules(node.left, [...conds, { feat: f, op: "<=", thr: node.thr }]),
    ...treeToRules(node.right, [...conds, { feat: f, op: ">", thr: node.thr }]),
  ];
}

function treePredict(node, x1, x2) {
  let n = node;
  while (!n.isLeaf) {
    const v = n.feat === "x1" ? x1 : x2;
    n = v <= n.thr ? n.left : n.right;
  }
  return n.prediction;
}

// ===========================================================================
//  METHOD 2 -- GREEDY DECISION SET (sequential covering)
//  Repeatedly grow a high-precision conjunction over a grid of candidate
//  thresholds, add it, remove the points it covers, repeat.
// ===========================================================================
function mineRules(rows, minPrecision, minCoverageFrac, maxRules = 8) {
  const N = rows.length;
  const minCov = Math.max(8, Math.floor(minCoverageFrac * N));
  const thresholds = Array.from({ length: 9 }, (_, i) => (i + 1) / 10);
  let remaining = [...rows];
  const rules = [];

  for (let r = 0; r < maxRules && remaining.length > minCov; r++) {
    let best = null;
    for (const target of [1, 0]) {
      // greedily add up to 3 conditions
      let conds = [];
      let pool = remaining;
      for (let depth = 0; depth < 3; depth++) {
        let bestCond = null;
        for (const feat of ["x1", "x2"]) {
          for (const thr of thresholds) {
            for (const op of ["<=", ">"]) {
              const sub = pool.filter((p) =>
                op === "<=" ? p[feat] <= thr : p[feat] > thr
              );
              if (sub.length < minCov) continue;
              const correct = sub.filter((p) => p.label === target).length;
              const prec = correct / sub.length;
              if (!bestCond || prec > bestCond.prec)
                bestCond = { feat, thr, op, prec, sub };
            }
          }
        }
        if (!bestCond) break;
        conds.push({ feat: bestCond.feat, op: bestCond.op, thr: bestCond.thr });
        pool = bestCond.sub;
        if (bestCond.prec >= minPrecision) break;
      }
      if (pool.length >= minCov) {
        const correct = pool.filter((p) => p.label === target).length;
        const prec = correct / pool.length;
        const score = prec * Math.log(pool.length + 1);
        if (prec >= minPrecision && (!best || score > best.score))
          best = { conds, pred: target, coverage: pool.length, precision: prec, score, covered: pool };
      }
    }
    if (!best) break;
    rules.push(best);
    const coveredSet = new Set(best.covered);
    remaining = remaining.filter((p) => !coveredSet.has(p));
  }
  return rules;
}

// ===========================================================================
//  METHOD 3 -- ANCHORS (local, perturbation-based, greedy precision growth)
//  For a chosen point, sample perturbations inside an axis-aligned box and
//  tighten the box one feature at a time until the black box agrees >= tau.
// ===========================================================================
function findAnchor(blackbox, x1, x2, tau, rng) {
  const target = blackbox(x1, x2);
  // candidate half-widths to try per feature, from loose to tight
  const widths = [0.5, 0.35, 0.25, 0.18, 0.12, 0.08, 0.05];
  let bounds = { x1: [0, 1], x2: [0, 1] };

  function precisionOf(b) {
    let agree = 0, total = 250;
    for (let i = 0; i < total; i++) {
      const s1 = b.x1[0] + rng() * (b.x1[1] - b.x1[0]);
      const s2 = b.x2[0] + rng() * (b.x2[1] - b.x2[0]);
      if (blackbox(s1, s2) === target) agree++;
    }
    return agree / total;
  }
  function coverageOf(b) {
    return (b.x1[1] - b.x1[0]) * (b.x2[1] - b.x2[0]);
  }

  // greedily tighten whichever feature gives the biggest precision jump
  let used = { x1: false, x2: false };
  for (let step = 0; step < 4; step++) {
    if (precisionOf(bounds) >= tau) break;
    let bestMove = null;
    for (const feat of ["x1", "x2"]) {
      const center = feat === "x1" ? x1 : x2;
      for (const w of widths) {
        const lo = Math.max(0, center - w), hi = Math.min(1, center + w);
        const trial = { ...bounds, [feat]: [lo, hi] };
        const prec = precisionOf(trial);
        const cov = coverageOf(trial);
        const score = prec + 0.05 * cov; // prefer precise, break ties by coverage
        if (prec >= tau && (!bestMove || score > bestMove.score))
          bestMove = { feat, bounds: trial, prec, cov, score };
      }
    }
    if (bestMove) { bounds = bestMove.bounds; used[bestMove.feat] = true; }
    else {
      // none hit tau; take the tightest single move that maximizes precision
      let fallback = null;
      for (const feat of ["x1", "x2"]) {
        const center = feat === "x1" ? x1 : x2;
        const w = widths[widths.length - 1];
        const trial = { ...bounds, [feat]: [Math.max(0, center - w), Math.min(1, center + w)] };
        const prec = precisionOf(trial);
        if (!fallback || prec > fallback.prec) fallback = { bounds: trial, prec, feat };
      }
      bounds = fallback.bounds; used[fallback.feat] = true;
    }
  }
  const prec = precisionOf(bounds);
  const cov = coverageOf(bounds);
  const conds = [];
  ["x1", "x2"].forEach((f) => {
    const [lo, hi] = bounds[f];
    if (lo > 0.001) conds.push({ feat: f, op: ">", thr: lo });
    if (hi < 0.999) conds.push({ feat: f, op: "<=", thr: hi });
  });
  return { target, bounds, precision: prec, coverage: cov, conds };
}

// ---------- pretty-print a condition list ---------------------------------
function condText(conds) {
  if (!conds.length) return "(always)";
  return conds
    .map((c) => `${c.feat} ${c.op} ${c.thr.toFixed(2)}`)
    .join("  AND  ");
}

// ===========================================================================
//  VISUAL: scatter + decision-region background on a canvas
// ===========================================================================
function Plot({ data, blackbox, overlay, onPick, picked, grid }) {
  const ref = useRef(null);
  const size = 320;

  useEffect(() => {
    const cv = ref.current;
    const ctx = cv.getContext("2d");
    ctx.clearRect(0, 0, size, size);

    // decision-region shading (sampled grid)
    if (grid) {
      const step = 4;
      for (let px = 0; px < size; px += step) {
        for (let py = 0; py < size; py += step) {
          const x1 = px / size, x2 = 1 - py / size;
          const yhat = grid(x1, x2);
          ctx.fillStyle = yhat === 1
            ? "rgba(236, 72, 110, 0.10)"
            : "rgba(56, 132, 255, 0.10)";
          ctx.fillRect(px, py, step, step);
        }
      }
    }

    // overlay rule box(es)
    if (overlay) {
      overlay.forEach((b) => {
        const x = b.x1[0] * size;
        const y = (1 - b.x2[1]) * size;
        const w = (b.x1[1] - b.x1[0]) * size;
        const h = (b.x2[1] - b.x2[0]) * size;
        ctx.strokeStyle = b.color || "#111";
        ctx.lineWidth = 2;
        ctx.setLineDash([5, 4]);
        ctx.strokeRect(x, y, w, h);
        ctx.setLineDash([]);
      });
    }

    // points
    data.forEach((p) => {
      const x = p.x1 * size, y = (1 - p.x2) * size;
      ctx.beginPath();
      ctx.arc(x, y, 2.6, 0, Math.PI * 2);
      ctx.fillStyle = p.y === 1 ? "#e0356a" : "#2f6bff";
      ctx.fill();
    });

    if (picked) {
      const x = picked.x1 * size, y = (1 - picked.x2) * size;
      ctx.beginPath();
      ctx.arc(x, y, 7, 0, Math.PI * 2);
      ctx.strokeStyle = "#111";
      ctx.lineWidth = 2.5;
      ctx.stroke();
    }
  }, [data, overlay, picked, grid]);

  return (
    <canvas
      ref={ref}
      width={size}
      height={size}
      onClick={(e) => {
        if (!onPick) return;
        const rect = e.target.getBoundingClientRect();
        const x1 = (e.clientX - rect.left) / rect.width;
        const x2 = 1 - (e.clientY - rect.top) / rect.height;
        onPick({ x1: Math.min(1, Math.max(0, x1)), x2: Math.min(1, Math.max(0, x2)) });
      }}
      style={{
        width: "100%", maxWidth: 360, aspectRatio: "1", borderRadius: 12,
        background: "#fbfaf7", border: "1px solid #e7e2d8",
        cursor: onPick ? "crosshair" : "default", display: "block",
      }}
    />
  );
}

// ---------- small UI atoms -------------------------------------------------
function Slider({ label, value, set, min, max, step, fmt }) {
  return (
    <div style={{ marginBottom: 14 }}>
      <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12, marginBottom: 4 }}>
        <span style={{ color: "#6b6457", letterSpacing: 0.3 }}>{label}</span>
        <span style={{ fontWeight: 600, fontVariantNumeric: "tabular-nums", color: "#1c1a16" }}>
          {fmt ? fmt(value) : value}
        </span>
      </div>
      <input type="range" min={min} max={max} step={step} value={value}
        onChange={(e) => set(parseFloat(e.target.value))}
        style={{ width: "100%", accentColor: "#c2410c" }} />
    </div>
  );
}

function RuleCard({ conds, pred, stats, accent }) {
  return (
    <div style={{
      border: "1px solid #e7e2d8", borderLeft: `3px solid ${accent}`,
      borderRadius: 8, padding: "10px 12px", marginBottom: 8, background: "#fff",
    }}>
      <div style={{ fontFamily: "ui-monospace, monospace", fontSize: 12.5, lineHeight: 1.5, color: "#1c1a16" }}>
        <span style={{ color: "#c2410c", fontWeight: 700 }}>IF</span> {condText(conds)}{" "}
        <span style={{ color: "#c2410c", fontWeight: 700 }}>THEN</span>{" "}
        class = <b style={{ color: pred === 1 ? "#e0356a" : "#2f6bff" }}>{pred}</b>
      </div>
      {stats && (
        <div style={{ fontSize: 11, color: "#8a8170", marginTop: 5, fontVariantNumeric: "tabular-nums" }}>
          {stats}
        </div>
      )}
    </div>
  );
}

// ===========================================================================
//  MAIN APP
// ===========================================================================
export default function App() {
  const [tab, setTab] = useState("demo");
  const [seed, setSeed] = useState(101);
  const [noise, setNoise] = useState(0.08);
  const [npts, setNpts] = useState(500);

  const [maxDepth, setMaxDepth] = useState(3);
  const [minLeaf, setMinLeaf] = useState(15);
  const [minPrec, setMinPrec] = useState(0.8);
  const [minCov, setMinCov] = useState(0.05);
  const [tau, setTau] = useState(0.9);
  const [picked, setPicked] = useState({ x1: 0.5, x2: 0.5 });

  // data + black box
  const data = useMemo(() => makeData(npts, noise, seed), [npts, noise, seed]);
  const blackbox = useMemo(() => makeBlackBox(data), [data]);

  // label every point with the BLACK BOX prediction (this is what rules mimic)
  const labeled = useMemo(
    () => data.map((p) => ({ ...p, label: blackbox(p.x1, p.x2) })),
    [data, blackbox]
  );

  // METHOD 1: surrogate tree
  const tree = useMemo(
    () => buildTree(labeled, 0, maxDepth, minLeaf),
    [labeled, maxDepth, minLeaf]
  );
  const treeRules = useMemo(() => treeToRules(tree), [tree]);
  const treeFidelity = useMemo(() => {
    let agree = 0;
    labeled.forEach((p) => { if (treePredict(tree, p.x1, p.x2) === p.label) agree++; });
    return agree / labeled.length;
  }, [tree, labeled]);

  // METHOD 2: greedy decision set
  const minedRules = useMemo(
    () => mineRules(labeled, minPrec, minCov),
    [labeled, minPrec, minCov]
  );

  // METHOD 3: anchor for the picked point
  const anchor = useMemo(() => {
    const rng = mulberry32(Math.floor((picked.x1 + picked.x2) * 100000) + seed);
    return findAnchor(blackbox, picked.x1, picked.x2, tau, rng);
  }, [blackbox, picked, tau, seed]);

  const C = { tree: "#0d9488", mine: "#c2410c", anchor: "#7c3aed" };

  const tabBtn = (id, label) => (
    <button onClick={() => setTab(id)} style={{
      padding: "7px 14px", border: "none", borderRadius: 999, cursor: "pointer",
      fontSize: 13, fontWeight: 600, letterSpacing: 0.2,
      background: tab === id ? "#1c1a16" : "transparent",
      color: tab === id ? "#f4f1ea" : "#6b6457",
    }}>{label}</button>
  );

  return (
    <div style={{
      minHeight: "100vh", background: "#f4f1ea", color: "#1c1a16",
      fontFamily: "Inter, system-ui, sans-serif", padding: "28px 18px",
    }}>
      <div style={{ maxWidth: 1080, margin: "0 auto" }}>
        {/* header */}
        <div style={{ marginBottom: 6, fontSize: 12, letterSpacing: 2, color: "#c2410c", fontWeight: 700 }}>
          EXPLAINABLE ML · INTERACTIVE DEMO
        </div>
        <h1 style={{ fontSize: 34, margin: "0 0 6px", fontWeight: 800, letterSpacing: -1 }}>
          Rule-Extraction Playground
        </h1>
        <p style={{ margin: "0 0 18px", color: "#6b6457", maxWidth: 640, lineHeight: 1.5 }}>
          A black-box classifier learns a messy boundary. Three methods translate it into
          plain IF–THEN rules. Move the sliders and watch the rules and decision regions react.
        </p>

        <div style={{ display: "flex", gap: 6, marginBottom: 22, flexWrap: "wrap" }}>
          {tabBtn("demo", "Demos")}
          {tabBtn("story", "Story")}
          {tabBtn("slides", "Slides")}
          {tabBtn("code", "How the code works")}
          {tabBtn("cheat", "Cheat sheet")}
        </div>

        {tab === "demo" && (
          <>
            {/* dataset controls */}
            <div style={{
              background: "#fff", border: "1px solid #e7e2d8", borderRadius: 14,
              padding: 18, marginBottom: 18, display: "grid",
              gridTemplateColumns: "1fr 1fr 1fr", gap: 18,
            }}>
              <Slider label="LABEL NOISE" value={noise} set={setNoise} min={0} max={0.3} step={0.01} fmt={(v) => `${Math.round(v * 100)}%`} />
              <Slider label="POINTS" value={npts} set={setNpts} min={150} max={800} step={50} />
              <Slider label="SEED" value={seed} set={setSeed} min={1} max={300} step={1} />
            </div>

            <div style={{ display: "grid", gridTemplateColumns: "minmax(280px, 360px) 1fr", gap: 22, alignItems: "start" }}>
              {/* left: plot for the active sub-view */}
              <div style={{ position: "sticky", top: 18 }}>
                <Plot
                  data={labeled}
                  blackbox={blackbox}
                  grid={(x1, x2) => blackbox(x1, x2)}
                  overlay={tab === "demo" ? [{ ...anchor.bounds, color: C.anchor }] : null}
                  onPick={setPicked}
                  picked={picked}
                />
                <div style={{ fontSize: 11, color: "#8a8170", marginTop: 8, lineHeight: 1.5 }}>
                  Shaded = black-box decision regions. Dots = data (red class 1, blue class 0).
                  Dashed purple box = the anchor for the circled point. <b>Click anywhere to move it.</b>
                </div>
              </div>

              {/* right: the three methods stacked */}
              <div>
                {/* METHOD 1 */}
                <Section title="1 · Global decision-tree surrogate" accent={C.tree}
                  badge={`fidelity ${(treeFidelity * 100).toFixed(1)}%`}>
                  <div style={{ display: "flex", gap: 16, marginBottom: 12 }}>
                    <div style={{ flex: 1 }}>
                      <Slider label="MAX DEPTH" value={maxDepth} set={setMaxDepth} min={1} max={5} step={1} />
                    </div>
                    <div style={{ flex: 1 }}>
                      <Slider label="MIN LEAF" value={minLeaf} set={setMinLeaf} min={5} max={40} step={5} />
                    </div>
                  </div>
                  <div style={{ maxHeight: 230, overflowY: "auto", paddingRight: 4 }}>
                    {treeRules
                      .sort((a, b) => b.support - a.support)
                      .map((r, i) => (
                        <RuleCard key={i} conds={r.conds} pred={r.pred} accent={C.tree}
                          stats={`support ${r.support} · purity ${(r.purity * 100).toFixed(0)}%`} />
                      ))}
                  </div>
                </Section>

                {/* METHOD 2 */}
                <Section title="2 · Greedy decision set (rule miner)" accent={C.mine}
                  badge={`${minedRules.length} rules`}>
                  <div style={{ display: "flex", gap: 16, marginBottom: 12 }}>
                    <div style={{ flex: 1 }}>
                      <Slider label="MIN PRECISION" value={minPrec} set={setMinPrec} min={0.6} max={0.98} step={0.02} fmt={(v) => `${Math.round(v * 100)}%`} />
                    </div>
                    <div style={{ flex: 1 }}>
                      <Slider label="MIN COVERAGE" value={minCov} set={setMinCov} min={0.02} max={0.2} step={0.01} fmt={(v) => `${Math.round(v * 100)}%`} />
                    </div>
                  </div>
                  {minedRules.length === 0 && (
                    <div style={{ fontSize: 13, color: "#8a8170", padding: 8 }}>
                      No rule clears these thresholds. Lower precision or coverage.
                    </div>
                  )}
                  {minedRules.map((r, i) => (
                    <RuleCard key={i} conds={r.conds} pred={r.pred} accent={C.mine}
                      stats={`coverage ${r.coverage} · precision ${(r.precision * 100).toFixed(0)}%`} />
                  ))}
                </Section>

                {/* METHOD 3 */}
                <Section title="3 · Local anchor (explains one prediction)" accent={C.anchor}
                  badge={`precision ${(anchor.precision * 100).toFixed(0)}%`}>
                  <Slider label="PRECISION TARGET τ" value={tau} set={setTau} min={0.7} max={0.99} step={0.01} fmt={(v) => `${Math.round(v * 100)}%`} />
                  <div style={{ fontSize: 12.5, color: "#6b6457", marginBottom: 10 }}>
                    Point ({picked.x1.toFixed(2)}, {picked.x2.toFixed(2)}) → black box says{" "}
                    <b style={{ color: anchor.target === 1 ? "#e0356a" : "#2f6bff" }}>class {anchor.target}</b>.
                    The anchor is the smallest box around it where the model keeps that answer ≥ τ of the time:
                  </div>
                  <RuleCard conds={anchor.conds} pred={anchor.target} accent={C.anchor}
                    stats={`precision ${(anchor.precision * 100).toFixed(0)}% · coverage ${(anchor.coverage * 100).toFixed(0)}% of space`} />
                </Section>
              </div>
            </div>
          </>
        )}

        {tab === "story" && <Story />}
        {tab === "slides" && <Slides />}
        {tab === "code" && <CodeExplain />}
        {tab === "cheat" && <Cheat />}

        <div style={{ marginTop: 36, paddingTop: 16, borderTop: "1px solid #e7e2d8", fontSize: 11.5, color: "#a39a87" }}>
          Built as a working demo — every rule above is computed live in your browser from a k-NN black box.
          Methods after Ribeiro, Singh &amp; Guestrin (Anchors, 2018); CART surrogate trees; sequential-covering rule sets.
        </div>
      </div>
    </div>
  );
}

function Slides() {
  const slides = [
    {
      kind: "title",
      eyebrow: "Explainable Machine Learning · Task 04",
      title: "Extracting Rules from ML Models",
      sub: "Turning an opaque classifier into plain IF–THEN rules a human can read, check, and trust.",
    },
    {
      eyebrow: "The problem",
      title: "Accurate is not the same as explainable",
      points: [
        "Random forests, boosting and neural nets are highly accurate and effectively opaque — you see an output, not a reason.",
        "A doctor, an auditor, or a denied applicant cannot act on “probability 0.87”. They need a reason in words.",
        "Accountability and regulation increasingly make “just trust the model” insufficient on its own.",
      ],
      foot: "Rule extraction is the bridge: keep the accurate model, produce reasons you can defend.",
    },
    {
      eyebrow: "The core idea",
      title: "Treat the model as an oracle",
      body: "We never inspect the model's internals. We feed it inputs, record its outputs, and fit something simple — made of rules — to that input→output behaviour. Because we only use predictions, the same approach works on any model. That property is called model-agnostic.",
      flow: ["Inputs", "Black box", "Outputs", "Rule learner", "IF–THEN rules"],
    },
    {
      eyebrow: "Two appetites",
      title: "Global rules vs. local rules",
      twoCol: [
        { h: "GLOBAL", sub: "One rule book for the whole model", items: ["Approximates the model everywhere", "Good for governance, audit, trust", "Methods: surrogate tree, decision set"] },
        { h: "LOCAL", sub: "One rule for a single decision", items: ["Explains one specific prediction", "Good for “why was MY case decided so?”", "Methods: anchors, LIME"] },
      ],
      foot: "Different jobs — you usually want both.",
    },
    {
      eyebrow: "Method 1 · Global",
      title: "Decision-tree surrogate",
      body: "Train a shallow tree to mimic the black box, then read each root-to-leaf path as a rule.",
      points: [
        "Split: at each node, keep the split that most reduces Gini impurity.",
        "Recurse: until max-depth / min-leaf stops growth — these knobs trade detail for simplicity.",
        "Read paths: every root→leaf path is one IF–THEN rule; the leaf's majority class is the THEN.",
      ],
      foot: "Fidelity = how often the tree's label matches the black box.",
    },
    {
      eyebrow: "Method 2 · Global",
      title: "Greedy decision set",
      body: "Instead of one tree, mine a short list of independent rules by sequential covering.",
      points: [
        "Grow a short, high-precision conjunction of conditions.",
        "Keep it if it clears the precision and coverage floors.",
        "Remove the points it covers, then repeat on what's left.",
      ],
      foot: "Result: standalone rules, each readable on its own. Trade-off: they can overlap or leave gaps, and greedy ≠ optimal.",
    },
    {
      eyebrow: "Method 3 · Local",
      title: "Anchors",
      body: "A high-precision rule for ONE prediction (Ribeiro, Singh & Guestrin, 2018 — the LIME authors' follow-up). Perturb the other features and watch the prediction; the anchor is the set of conditions that hold the answer in place at least τ of the time.",
      points: [
        "Precision (τ): how often the model agrees inside the rule — you set the floor.",
        "Coverage: how much of the input space the rule applies to — honest about its scope.",
      ],
      foot: "Innovation: high-probability precision guarantees via a bandit search — far fewer model calls than brute force.",
    },
    {
      eyebrow: "Choosing a method",
      title: "There is no free lunch",
      body: "Every method trades fidelity, coverage and simplicity. You cannot maximise all three — picking a method means picking which one to sacrifice. The demo's sliders ARE this trade-off.",
    },
    {
      eyebrow: "Required point 2",
      title: "How the generated code works",
      points: [
        "Black box: a k-NN classifier stands in for any opaque model; the rule methods only call predict().",
        "Surrogate tree: CART — split on best Gini reduction, recurse, walk paths into rules.",
        "Rule miner: sequential covering — grow precise rule, keep, remove covered points, repeat.",
        "Anchors: sample perturbations in a box, tighten until the model agrees ≥ τ of the time.",
      ],
      foot: "Everything runs live in the browser — each rule is computed from the black box on the spot.",
    },
    {
      eyebrow: "Required point 3",
      title: "How I used GenAI to build this",
      points: [
        "Understand: used AI to break the fragmented brief into plain language and find what was being asked.",
        "Research: learned the methods and concepts (global vs local, model-agnostic, precision, coverage).",
        "Build: generated the demo app and the slides with AI, refined against the brief.",
        "Stay in charge: questioned, re-prompted and corrected the output rather than accepting the first version.",
      ],
      foot: "GenAI literacy = using the tools to go faster AND staying accountable for every output.",
    },
    {
      kind: "title",
      eyebrow: "Live demo",
      title: "Three methods, one black box",
      sub: "Every rule computed in your browser. Move the sliders and watch fidelity, coverage and precision fight each other. Open the Demos tab to begin.",
    },
  ];

  const [i, setI] = useState(0);
  const s = slides[i];
  const accent = "#c2410c";
  const isTitle = s.kind === "title";
  const go = (d) => setI((p) => Math.min(slides.length - 1, Math.max(0, p + d)));

  return (
    <div>
      <div style={{
        background: isTitle ? "#1c1a16" : "#fff",
        color: isTitle ? "#f4f1ea" : "#1c1a16",
        border: "1px solid #e7e2d8", borderRadius: 16, padding: "38px 40px",
        minHeight: 420, display: "flex", flexDirection: "column",
        boxShadow: "0 1px 3px rgba(0,0,0,0.04)",
      }}>
        <div style={{ fontSize: 12, letterSpacing: 2, fontWeight: 700, color: isTitle ? "#5eead4" : accent, marginBottom: 10 }}>
          {s.eyebrow.toUpperCase()}
        </div>
        <h2 style={{ fontSize: isTitle ? 38 : 28, fontWeight: 800, margin: "0 0 16px", letterSpacing: -0.5, lineHeight: 1.1 }}>
          {s.title}
        </h2>
        {s.sub && <p style={{ fontSize: 18, lineHeight: 1.5, color: isTitle ? "#5eead4" : "#6b6457", margin: 0, maxWidth: 640 }}>{s.sub}</p>}
        {s.body && <p style={{ fontSize: 16, lineHeight: 1.6, color: "#4a453c", margin: "0 0 16px", maxWidth: 720 }}>{s.body}</p>}

        {s.flow && (
          <div style={{ display: "flex", flexWrap: "wrap", gap: 8, alignItems: "center", margin: "6px 0 4px" }}>
            {s.flow.map((f, k) => (
              <React.Fragment key={k}>
                <span style={{
                  padding: "8px 14px", borderRadius: 8, fontSize: 13.5, fontWeight: 600,
                  background: k === 1 ? "#1c1a16" : k === 4 ? "#5eead4" : "#f4f1ea",
                  color: k === 1 ? "#fff" : "#1c1a16",
                }}>{f}</span>
                {k < s.flow.length - 1 && <span style={{ color: accent, fontWeight: 700, fontSize: 18 }}>→</span>}
              </React.Fragment>
            ))}
          </div>
        )}

        {s.points && (
          <ul style={{ margin: "4px 0 0", paddingLeft: 0, listStyle: "none" }}>
            {s.points.map((p, k) => (
              <li key={k} style={{ display: "flex", gap: 12, marginBottom: 12, lineHeight: 1.5, color: "#4a453c", fontSize: 15.5 }}>
                <span style={{ flexShrink: 0, width: 22, height: 22, borderRadius: 999, background: `${accent}1a`, color: accent, fontWeight: 700, fontSize: 12, display: "flex", alignItems: "center", justifyContent: "center", marginTop: 2 }}>{k + 1}</span>
                <span>{p}</span>
              </li>
            ))}
          </ul>
        )}

        {s.twoCol && (
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 18, marginTop: 4 }}>
            {s.twoCol.map((c, k) => (
              <div key={k} style={{ background: "#f4f1ea", borderRadius: 12, padding: "18px 20px" }}>
                <div style={{ fontSize: 12, fontWeight: 700, letterSpacing: 2, color: k === 0 ? "#0d9488" : "#e0356a", marginBottom: 6 }}>{c.h}</div>
                <div style={{ fontSize: 17, fontWeight: 700, marginBottom: 12 }}>{c.sub}</div>
                <ul style={{ margin: 0, paddingLeft: 18, color: "#4a453c", fontSize: 14.5, lineHeight: 1.6 }}>
                  {c.items.map((it, j) => <li key={j} style={{ marginBottom: 4 }}>{it}</li>)}
                </ul>
              </div>
            ))}
          </div>
        )}

        {s.foot && (
          <p style={{ marginTop: "auto", paddingTop: 18, fontStyle: "italic", fontSize: 14.5, color: isTitle ? "#9fb4b0" : "#0b5f58" }}>
            {s.foot}
          </p>
        )}
      </div>

      {/* controls */}
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginTop: 14 }}>
        <button onClick={() => go(-1)} disabled={i === 0} style={navBtn(i === 0)}>← Prev</button>
        <div style={{ display: "flex", gap: 6 }}>
          {slides.map((_, k) => (
            <button key={k} onClick={() => setI(k)} aria-label={`Slide ${k + 1}`} style={{
              width: 9, height: 9, borderRadius: 999, border: "none", padding: 0, cursor: "pointer",
              background: k === i ? accent : "#d9d2c4",
            }} />
          ))}
        </div>
        <button onClick={() => go(1)} disabled={i === slides.length - 1} style={navBtn(i === slides.length - 1)}>Next →</button>
      </div>
      <div style={{ textAlign: "center", fontSize: 12, color: "#a39a87", marginTop: 8 }}>
        Slide {i + 1} of {slides.length}
      </div>
    </div>
  );
}
function navBtn(disabled) {
  return {
    padding: "9px 18px", borderRadius: 999, border: "1px solid #e7e2d8",
    background: disabled ? "#f4f1ea" : "#1c1a16", color: disabled ? "#c4bcab" : "#f4f1ea",
    fontWeight: 600, fontSize: 14, cursor: disabled ? "default" : "pointer",
  };
}

function Section({ title, accent, badge, children }) {
  return (
    <div style={{
      background: "#fff", border: "1px solid #e7e2d8", borderRadius: 14,
      padding: 18, marginBottom: 16,
    }}>
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: 14 }}>
        <h3 style={{ margin: 0, fontSize: 16, fontWeight: 700 }}>{title}</h3>
        {badge && (
          <span style={{
            fontSize: 11, fontWeight: 700, padding: "3px 9px", borderRadius: 999,
            background: `${accent}1a`, color: accent, fontVariantNumeric: "tabular-nums",
          }}>{badge}</span>
        )}
      </div>
      {children}
    </div>
  );
}

// ---------------- STORY tab ------------------------------------------------
function Story() {
  const steps = [
    ["The problem", "A modern classifier — random forest, gradient boosting, neural net — can be very accurate and completely opaque. A loan applicant, a doctor, or an auditor cannot act on a 0.87 probability. They need a reason they can read."],
    ["The trick", "We do not crack the model open. We treat it as an oracle: feed it inputs, record outputs, and fit something simple to that input→output behaviour. The simple thing is made of IF–THEN rules, which people reason about naturally."],
    ["Global vs local", "Two appetites. Global: one compact rule book that approximates the whole model — good for governance and trust. Local: one tight rule that nails a single decision — good for 'why was MY application denied?'. Different tools for each."],
    ["The trade-off", "Every method trades fidelity (how often the rules match the model), coverage (how much of the space they explain), and simplicity (how few, short rules). You cannot max all three. The sliders in the demo ARE that trade-off."],
    ["Why it matters now", "Regulation (e.g. the right to an explanation) and plain accountability mean shipping a black box is increasingly not enough. Rule extraction is the bridge between accuracy you can measure and reasons you can defend."],
  ];
  return (
    <div style={{ maxWidth: 720 }}>
      {steps.map(([h, b], i) => (
        <div key={i} style={{ display: "flex", gap: 18, marginBottom: 22 }}>
          <div style={{ fontSize: 28, fontWeight: 800, color: "#d9d2c4", lineHeight: 1, fontVariantNumeric: "tabular-nums" }}>
            {String(i + 1).padStart(2, "0")}
          </div>
          <div>
            <h3 style={{ margin: "0 0 6px", fontSize: 18 }}>{h}</h3>
            <p style={{ margin: 0, lineHeight: 1.6, color: "#4a453c" }}>{b}</p>
          </div>
        </div>
      ))}
    </div>
  );
}

// ---------------- CODE tab -------------------------------------------------
function CodeExplain() {
  const blocks = [
    ["The black box", "A k-nearest-neighbours classifier stands in for any opaque model. We never look inside it — the rule methods only call predict(x1, x2). Swap in a real model and nothing else changes; that is what 'model-agnostic' means."],
    ["Surrogate tree (Method 1)", "A textbook CART: at each node, scan candidate thresholds on each feature, pick the split that most reduces Gini impurity, recurse until max-depth / min-leaf stops it. Then walk every root→leaf path — each path IS one rule. Fidelity = how often the tree's label matches the black box."],
    ["Rule miner (Method 2)", "Sequential covering. Greedily grow a short high-precision conjunction, keep it if it clears the precision and coverage floors, delete the points it covers, and repeat on what's left. The result is a small unordered decision set, not a tree."],
    ["Anchors (Method 3)", "For one point, sample random perturbations inside an axis-aligned box and tighten the box one feature at a time until the black box agrees on ≥ τ of the samples. The surviving box, written as bounds, is the anchor: a local 'as long as these hold, the answer stays put' rule."],
    ["How GenAI built this", "The task itself was scaffolded with generative AI: research synthesised from Deep Research, the algorithm implementations drafted and refined through prompting, and this single-file React app generated and iterated against the brief — demonstrating the GenAI-literacy requirement directly."],
  ];
  return (
    <div style={{ maxWidth: 760 }}>
      {blocks.map(([h, b], i) => (
        <div key={i} style={{ background: "#fff", border: "1px solid #e7e2d8", borderRadius: 12, padding: 16, marginBottom: 12 }}>
          <h3 style={{ margin: "0 0 6px", fontSize: 15.5, fontFamily: "ui-monospace, monospace", color: "#c2410c" }}>{h}</h3>
          <p style={{ margin: 0, lineHeight: 1.6, color: "#4a453c", fontSize: 14.5 }}>{b}</p>
        </div>
      ))}
    </div>
  );
}

// ---------------- CHEAT tab ------------------------------------------------
function Cheat() {
  const rows = [
    ["Surrogate tree", "Global", "Mimic whole model with shallow tree, read paths as rules", "Complete & consistent rule book; one fidelity number", "Deeper tree → many rules; can disagree with model in noisy regions"],
    ["Decision set", "Global", "Sequential covering: greedy precise conjunctions", "Short, independent, human-friendly rules", "Rules can overlap or leave gaps; greedy ≠ optimal"],
    ["Anchors", "Local", "Tighten a perturbation box until precision ≥ τ", "High-precision, honest about scope (coverage)", "One rule per point; sampling cost; needs a data distribution"],
    ["LIME (context)", "Local", "Fit a linear model on perturbations near a point", "Feature weights, works on any input type", "Linear ≈ can mislead on sharp boundaries; not a hard rule"],
  ];
  return (
    <div style={{ overflowX: "auto" }}>
      <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 13.5, background: "#fff", borderRadius: 12, overflow: "hidden" }}>
        <thead>
          <tr style={{ background: "#1c1a16", color: "#f4f1ea", textAlign: "left" }}>
            {["Method", "Scope", "How it works", "Strengths", "Watch out for"].map((h) => (
              <th key={h} style={{ padding: "10px 12px", fontWeight: 600 }}>{h}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i} style={{ borderTop: "1px solid #e7e2d8" }}>
              {r.map((c, j) => (
                <td key={j} style={{ padding: "10px 12px", verticalAlign: "top", color: j === 0 ? "#1c1a16" : "#4a453c", fontWeight: j === 0 ? 700 : 400, lineHeight: 1.45 }}>
                  {c}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

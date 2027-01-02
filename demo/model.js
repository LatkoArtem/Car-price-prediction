// The model of the demo, without a server. The page and the tests run this same file; demo_model.py writes model.json.

/**
 * Unpacks trees into flat arrays, one place per node. `nodes` holds every tree in pre-order: 2 * split + (1 if a gap goes left),
 * or -1 for a leaf. A split compares a feature with a limit, or looks the make up in a list of makes that go left.
 */
function unpack({ nodes, leaves, counts }, { splitFeature, splitValue, leafUnit, makes }) {
  const size = nodes.length, floats = () => new Float64Array(size), whole = () => new Int32Array(size)
  const t = { roots: [], feature: whole(), limit: floats(), list: new Array(size).fill(null), gapLeft: whole(), left: whole(), right: whole(), value: floats(), count: whole(), mean: floats() }
  const lists = splitValue.map(v => Array.isArray(v) ? makes.map((_, code) => v.includes(code)) : null)
  let at = 0, leaf = 0
  const read = () => {
    const id = at++, code = nodes[id]
    if (code < 0) {                               // a leaf: `left` stays 0, and no child can be node 0
      t.value[id] = t.mean[id] = leaves[leaf] * leafUnit
      t.count[id] = counts[leaf++]
      return id
    }
    const split = code >> 1
    t.feature[id] = splitFeature[split]
    t.gapLeft[id] = code % 2
    if (lists[split]) t.list[id] = lists[split]; else t.limit[id] = splitValue[split]
    const a = t.left[id] = read(), b = t.right[id] = read()
    t.count[id] = t.count[a] + t.count[b]
    t.mean[id] = (t.mean[a] * t.count[a] + t.mean[b] * t.count[b]) / t.count[id]
    return id
  }
  while (at < size) t.roots.push(read())
  return t
}

/** The child this car goes to. NaN is a gap. */
function next(t, id, x) {
  const v = x[t.feature[id]], list = t.list[id]
  return (list ? list[v] === true : v !== v ? t.gapLeft[id] : v <= t.limit[id]) ? t.left[id] : t.right[id]
}

function sum(t, x) {
  let total = 0
  for (let id of t.roots) {
    while (t.left[id]) id = next(t, id, x)
    total += t.value[id]
  }
  return total
}

/**
 * TreeSHAP (Lundberg et al., 2018, algorithm 2): what each feature adds to one prediction. The last item is the average.
 *
 * A path is the features met on the way down, with the share of cars that would pass if the feature were unknown (zero), whether
 * this car passes (one), and a weight. Every step down writes its longer copy of the path further along in the same four arrays.
 */
const feature = new Int32Array(1024), zero = new Float64Array(1024), one = new Float64Array(1024), weight = new Float64Array(1024)

function shap(t, x) {
  const phi = new Float64Array(x.length + 1)

  function walk(id, depth, parent, z, o, f) {
    const at = parent + depth
    for (let i = 0; i < depth; i++) {
      feature[at + i] = feature[parent + i]; zero[at + i] = zero[parent + i]; one[at + i] = one[parent + i]; weight[at + i] = weight[parent + i]
    }
    feature[at + depth] = f; zero[at + depth] = z; one[at + depth] = o; weight[at + depth] = depth ? 0 : 1
    for (let i = depth - 1; i >= 0; i--) {
      weight[at + i + 1] += o * weight[at + i] * (i + 1) / (depth + 1)
      weight[at + i] = z * weight[at + i] * (depth - i) / (depth + 1)
    }
    if (!t.left[id]) {
      for (let i = 1; i <= depth; i++) phi[feature[at + i]] += without(at, depth, i, false) * (one[at + i] - zero[at + i]) * t.value[id]
      return
    }
    const mine = t.feature[id], hot = next(t, id, x), cold = hot === t.left[id] ? t.right[id] : t.left[id]
    let inZero = 1, inOne = 1, seen = 1
    while (seen <= depth && feature[at + seen] !== mine) seen++
    if (seen <= depth) {
      inZero = zero[at + seen]
      inOne = one[at + seen]
      without(at, depth--, seen, true)
    }
    walk(hot, depth + 1, at, inZero * t.count[hot] / t.count[id], inOne, mine)
    walk(cold, depth + 1, at, inZero * t.count[cold] / t.count[id], 0, mine)
  }

  for (const root of t.roots) {
    phi[x.length] += t.mean[root]
    walk(root, 0, 0, 1, 1, -1)
  }
  return phi
}

/** The sum of the weights of a path as if its step `k` had never been taken. With `remove` the step is really taken out. */
function without(at, depth, k, remove) {
  const z = zero[at + k], o = one[at + k]
  let carry = weight[at + depth], total = 0
  for (let i = depth - 1; i >= 0; i--) {
    const w = o ? carry * (depth + 1) / ((i + 1) * o) : weight[at + i] * (depth + 1) / (z * (depth - i))
    if (o) carry = weight[at + i] - w * z * (depth - i) / (depth + 1)
    if (remove) weight[at + i] = w
    total += w
  }
  if (remove) for (let i = at + k; i < at + depth; i++) { feature[i] = feature[i + 1]; zero[i] = zero[i + 1]; one[i] = one[i + 1] }
  return total
}

export function createModel(json) {
  const price = unpack(json.price, json), spread = unpack(json.spread, json)
  const { features, groups } = json

  /** A car {brand, model, year, miles, hp, liters, cyl, fuel, manual, accident} as the numbers the trees read. */
  function row(car) {
    const [level, years] = json.models[car.brand]?.[car.model] ?? [json.brands[car.brand] ?? 0, []], make = json.makes.indexOf(car.brand)
    let near = 0
    for (const year of years) if (Math.abs(year - car.year) <= 3) near++
    const all = {
      ...car, level, near, seen: years.length, brand: make < 0 ? null : make,
      electric: car.fuel === 'Electric' || car.fuel === 'Hydrogen', hybrid: car.fuel === 'Hybrid' || car.fuel === 'Plug-in hybrid', diesel: car.fuel === 'Diesel',
    }
    return Float64Array.from(features, name => all[name] ?? NaN)
  }

  return {
    predict(car) {
      const x = row(car), log = sum(price, x), width = Math.max(json.minSpread, sum(spread, x))
      return { price: Math.exp(log), low: Math.exp(log - json.below * width), high: Math.exp(log + json.above * width) }
    },
    /** What moved the price away from the start, in dollars. The start is its average answer. It averages logarithms, so this is lower than the average price. The parts add up to price - start exactly. */
    explain(car) {
      const phi = shap(price, row(car)), start = Math.exp(phi[features.length])
      let log = 0
      for (let i = 0; i < features.length; i++) log += phi[i]
      // The trees add up logarithms. One rate of dollars per unit of logarithm turns them into money (the LMDI rule).
      const full = start * Math.exp(log), rate = Math.abs(log) < 1e-9 ? start : (full - start) / log
      const parts = Object.entries(groups).map(([name, members]) => ({ name, dollars: rate * members.reduce((s, f) => s + phi[features.indexOf(f)], 0) }))
      return { start, price: full, parts }
    },
    shap: car => [...shap(price, row(car))],
  }
}

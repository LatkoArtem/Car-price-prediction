// The model of the demo, without a server. The page and the tests run this same file; demo_model.py writes model.json.

/** Unpacks a list of trees. `nodes` holds every tree in pre-order: 2 * split + (1 if a gap goes left), or -1 for a leaf. */
function unpack({ nodes, leaves, counts }, { splitFeature, splitValue, leafUnit }) {
  const trees = []
  let at = 0, leaf = 0
  const read = tree => {
    const id = tree.length, code = nodes[at++]
    if (code < 0) {
      tree.push({ value: leaves[leaf] * leafUnit, count: counts[leaf++] })
      return id
    }
    const node = { feature: splitFeature[code >> 1], limit: splitValue[code >> 1], gapLeft: code % 2 === 1 }
    tree.push(node)
    node.left = read(tree)
    node.right = read(tree)
    node.count = tree[node.left].count + tree[node.right].count
    return id
  }
  while (at < nodes.length) { const tree = []; read(tree); trees.push(tree) }
  return trees
}

// A limit is a number, or a list of makes that go left. null is a gap.
const next = ({ limit, gapLeft, left, right, feature }, x) => {
  const v = x[feature]
  return (Array.isArray(limit) ? limit.includes(v) : v === null ? gapLeft : v <= limit) ? left : right
}

function sum(trees, x) {
  let total = 0
  for (const tree of trees) {
    let node = tree[0]
    while (node.limit !== undefined) node = tree[next(node, x)]
    total += node.value
  }
  return total
}

/** TreeSHAP (Lundberg et al., 2018, algorithm 2): what each feature adds to one prediction. The last item is the average. */
function shap(trees, x) {
  const phi = new Array(x.length + 1).fill(0)
  for (const tree of trees) {
    const mean = id => tree[id].limit === undefined ? tree[id].value
      : (mean(tree[id].left) * tree[tree[id].left].count + mean(tree[id].right) * tree[tree[id].right].count) / tree[id].count
    phi[x.length] += mean(0)

    const walk = (id, path, zero, one, feature) => {
      // path: the features met on the way, with the shares of paths that pass when a feature is unknown (zero) or known (one)
      path = path.map(p => ({ ...p }))
      path.push({ feature, zero, one, weight: path.length ? 0 : 1 })
      const depth = path.length - 1
      for (let i = depth - 1; i >= 0; i--) {
        path[i + 1].weight += one * path[i].weight * (i + 1) / (depth + 1)
        path[i].weight = zero * path[i].weight * (depth - i) / (depth + 1)
      }
      const node = tree[id]
      if (node.limit === undefined) {
        for (let i = 1; i <= depth; i++) phi[path[i].feature] += unwind(path, i).total * (path[i].one - path[i].zero) * node.value
        return
      }
      let inZero = 1, inOne = 1
      const seen = path.findIndex((p, i) => i && p.feature === node.feature)
      if (seen > 0) {
        inZero = path[seen].zero
        inOne = path[seen].one
        path = unwind(path, seen).path
      }
      const hot = next(node, x), cold = hot === node.left ? node.right : node.left
      walk(hot, path, inZero * tree[hot].count / node.count, inOne, node.feature)
      walk(cold, path, inZero * tree[cold].count / node.count, 0, node.feature)
    }
    walk(0, [], 1, 1, -1)
  }
  return phi
}

/** The path as if feature `at` had never been on it, and the sum of its weights. */
function unwind(path, at) {
  const depth = path.length - 1, { zero, one } = path[at], out = path.map(p => ({ ...p }))
  let carry = path[depth].weight, total = 0
  for (let i = depth - 1; i >= 0; i--) {
    if (one) {
      const before = out[i].weight
      out[i].weight = carry * (depth + 1) / ((i + 1) * one)
      carry = before - out[i].weight * zero * (depth - i) / (depth + 1)
    } else {
      out[i].weight = out[i].weight * (depth + 1) / (zero * (depth - i))
    }
    total += out[i].weight
  }
  for (let i = at; i < depth; i++) Object.assign(out[i], { feature: out[i + 1].feature, zero: out[i + 1].zero, one: out[i + 1].one })
  out.pop()
  return { path: out, total }
}

export function createModel(json) {
  const price = unpack(json.price, json), spread = unpack(json.spread, json)
  const { features, groups } = json

  /** A car {brand, model, year, miles, hp, liters, cyl, fuel, manual, accident} as the numbers the trees read. */
  const row = car => {
    const [level, years] = json.models[car.brand]?.[car.model] ?? [json.brands[car.brand] ?? 0, []], make = json.makes.indexOf(car.brand)
    const all = {
      ...car, level, brand: make < 0 ? null : make, seen: years.length, near: years.filter(y => Math.abs(y - car.year) <= 3).length,
      electric: +['Electric', 'Hydrogen'].includes(car.fuel), hybrid: +['Hybrid', 'Plug-in hybrid'].includes(car.fuel), diesel: +(car.fuel === 'Diesel'),
    }
    return features.map(name => all[name] ?? null)
  }

  return {
    row,
    predict(car) {
      const x = row(car), log = sum(price, x), width = Math.max(json.minSpread, sum(spread, x))
      return { price: Math.exp(log), low: Math.exp(log - json.below * width), high: Math.exp(log + json.above * width) }
    },
    /** What moved the price away from the average car, in dollars. The parts add up to price - start exactly. */
    explain(car) {
      const phi = shap(price, row(car)), start = Math.exp(phi[features.length])
      const log = phi.reduce((a, b) => a + b, 0) - phi[features.length], full = start * Math.exp(log)
      // The trees add up logarithms. One share of dollars per unit of logarithm turns them into money (the LMDI rule).
      const rate = Math.abs(log) < 1e-9 ? start : (full - start) / log
      const parts = Object.entries(groups).map(([name, members]) => ({ name, dollars: rate * members.reduce((s, f) => s + phi[features.indexOf(f)], 0) }))
      return { start, price: full, parts }
    },
    shap: car => shap(price, row(car)),
  }
}

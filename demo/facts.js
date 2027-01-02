// What the page says about the listings, without the page itself, so that the tests can run it with Node.
// `data` holds the listings as columns, and a listing is its number in them.

/** Listings of the same model within three years. */
export const near = (data, rows, year) => rows.filter(i => Math.abs(data.year[i] - year) <= 3)

/** The five listings closest to the car in year, mileage and engine. */
export function closest(data, rows, car) {
  const hp = i => data.engines[data.engine[i]][2], mine = data.engines[car.engine][2]
  const gap = i => Math.abs(data.year[i] - car.year) / 3 + Math.abs(data.miles[i] - car.miles) / 25000 + (hp(i) && mine ? Math.abs(Math.log(hp(i) / mine)) * 5 : data.engine[i] === car.engine ? 0 : .7)
    + (data.accident[i] !== car.accident) * .3 + (data.manual[i] !== car.manual) * .3
  return rows.map(i => [gap(i), i]).sort((a, b) => a[0] - b[0]).slice(0, 5).map(([, i]) => i)
}

/**
 * What the listings say about a range. `all`: every one within three years asks more than the range, or every one asks less.
 * `closest`: only the five closest do, and others do not. `few`: there are fewer than five to compare with. Otherwise `usual`.
 * `mixed`: some of the closest are further away than three years.
 */
export function judge(data, rows, similar, year, { low, high }) {
  const around = near(data, rows, year), prices = around.map(i => data.price[i]), mixed = !similar.every(i => around.includes(i))
  const side = list => !list.length ? 0 : list.every(p => p > high) ? 1 : list.every(p => p < low) ? -1 : 0
  const all = side(prices), some = mixed ? 0 : side(similar.map(i => data.price[i]))
  return { says: all ? 'all' : some ? 'closest' : around.length < 5 ? 'few' : 'usual', above: (all || some) > 0, count: around.length, mixed,
    years: [Math.min(...around.map(i => data.year[i])), Math.max(...around.map(i => data.year[i]))], edge: all > 0 ? Math.min(...prices) : Math.max(...prices) }
}

/** The ends of the price scale. It grows to take in the prices around the range, but by one width of the range at most, or the range itself becomes a dot. */
export function scaleOf({ low, high }, prices) {
  const width = high - low, seen = prices.filter(p => p >= low - width && p <= high + width)
  return [Math.max(0, Math.min(low - .35 * width, ...seen)), Math.max(high + .35 * width, ...seen)]
}

/** The end of the mileage axis, far enough for every mileage in the list. */
export const milesAxis = miles => [150000, 200000, 250000, 300000, 400000].find(end => end >= Math.max(...miles)) ?? 450000

/** The price axis for lines that reach `highest`. It makes room for listings up to a quarter above them; dearer ones would flatten the lines. */
export function priceAxis(highest, prices) {
  const top = Math.max(highest, ...prices.filter(p => p <= highest * 1.25)), raw = top / 4, unit = 10 ** Math.floor(Math.log10(raw)), gap = [1, 2, 2.5, 5, 10].find(k => k * unit >= raw) * unit
  return { gap, end: Math.ceil(top / gap) * gap }
}

/** A number the way people type it: 45000, 45 000, 45,000, 45.000, 45000.5, 45k, 45 тис. Null if it is anything else. */
export function readNumber(text) {
  const [, digits, thousands] = text.toLowerCase().replace(/\s/g, '').match(/^([\d.,]+)(k|к|тис\.?)?(?:mi|miles?|миль|милі|миля)?$/) ?? []
  if (!digits) return null
  const plain = thousands ? digits : digits.replace(/^(\d{1,3}(?:[.,]\d{3})+)(?:[.,]\d+)?$/, (_, whole) => whole.replace(/[.,]/g, ''))
  const value = Math.floor(plain.replace(',', '.') * (thousands ? 1000 : 1))
  return Number.isFinite(value) ? value : null
}

/** The part of the address after #: the car in the form, or the number of a set-aside listing. Listings and engines never change their numbers, they are rows of cars.json. */
export const toLink = (car, test) => '#' + new URLSearchParams(test === null ? { make: car.brand, model: car.model, year: car.year, miles: car.miles, engine: car.engine, manual: car.manual, accident: car.accident } : { listing: test })

/** Reads such an address. Null if it names no make of the data; the page moves other odd values to the closest possible ones. */
export function fromLink(data, hash) {
  const q = new URLSearchParams(hash.slice(1)), whole = name => /^\d{1,7}$/.test(q.get(name)) ? +q.get(name) : undefined
  if (data.unseen[whole('listing')]) return { test: whole('listing') }
  if (!data.brands.includes(q.get('make'))) return null
  return { test: null, car: { brand: q.get('make'), model: q.get('model'), year: whole('year') ?? 2019, miles: whole('miles') ?? 45000, engine: whole('engine'), manual: +(whole('manual') === 1), accident: +(whole('accident') === 1) } }
}

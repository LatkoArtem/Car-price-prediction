import { createModel } from './model.js'

const $ = id => document.getElementById(id)
const TEXT = {
  en: {
    name: 'Used car price', code: 'Code on GitHub', question: 'What is this car worth?', title: 'What is this car worth?',
    brand: 'Make', model: 'Model', year: 'Year', yearSlider: 'Year, slider', miles: 'Mileage', milesSlider: 'Mileage, slider', mi: 'mi',
    engine: 'Engine', gearbox: 'Gearbox', automatic: 'Automatic', manual: 'Manual', accidents: 'Accidents', none: 'None', some: '1 or more',
    test: 'Test it on a listing it never saw', why: 'What moved the price', chart: 'Price by mileage and year', similar: 'Similar listings', trust: 'How far to trust it',
    yearHint: (a, b) => a === b ? `only ${a} in the data` : `${a} to ${b}`, milesHint: () => '',
    mileage: n => `${num(n)}\u00a0${n === 1 ? 'mile' : 'miles'}`,
    liters: v => `${v.toFixed(1)}\u00a0L`, cyl: n => `${n}\u00a0cylinders`, hp: n => `${n}\u00a0hp`, noEngine: 'Not stated in the listings',
    fuel: { 'Flex fuel': 'flex fuel', Hybrid: 'hybrid', 'Plug-in hybrid': 'plug-in hybrid', Diesel: 'diesel', Electric: 'Electric', Hydrogen: 'Hydrogen' },
    low: 'low', high: 'high', dots: 'Grey dots are the similar listings below.',
    range: 'Eight out of ten asking prices fall inside a range like this.',
    few: n => n === 0 ? '<b>No similar listings.</b> The model leans on the make and the engine, so the range is wider.' : `<b>Only ${n} similar ${n === 1 ? 'listing' : 'listings'}</b> within three years, so the range is wider.`,
    doubt: 'Do not trust this one', apart: more => `<b>Do not trust this one.</b> Every listing of this model from those years asks ${more ? 'more' : 'less'} than the range.`,
    spoken: (car, price, low, high) => `${car}: ${price}, range from ${low} to ${high}`,
    checked: (price, off, inside) => `The seller asked <i></i><b>${price}</b>. The estimate is ${off} and the asking price is <b>${inside ? 'inside' : 'outside'} the range</b>. This listing was set aside before training.`,
    over: p => `${p}% higher`, under: p => `${p}% lower`, same: 'the same',
    start: 'Average car in the data', end: 'This car',
    parts: { model: 'Model', year: 'Year', miles: 'Mileage', engine: 'Engine', gearbox: 'Gearbox', accident: 'Accidents' },
    accidentIs: v => v ? 'At least one reported' : 'None reported', hadAccident: 'accident reported',
    chartSub: (year, a, b) => `Everything else stays as in the form. The shaded band is the range for ${year}, the dots are listings of this model from ${a} to ${b}. Choose a point to set the mileage.`,
    chartLabel: (car, a, b, m) => `${car}: ${a} with no mileage, ${b} with ${m}.`,
    similarSub: n => n ? `The closest in year, mileage and engine out of ${n} ${n === 1 ? 'listing' : 'listings'} of this model. Choose one to fill in the form.` : 'There are no other listings of this model in the data.',
    trustSub: s => `Before training, ${s.cars} listings were set aside. Half of the estimates for them are within ${s.median}% of the asking price.`,
    trustHead: ['Asking price', 'Listings', 'Typical error', 'Inside the range'], tiers: (a, b) => [`Under ${a}`, `${a} to ${b}`, `Over ${b}`], all: 'All',
    about: 'A study project, not an appraisal. It knows asking prices from the US market in 2023, in US dollars, and nothing about the condition of a particular car. The model runs in your browser and sends nothing anywhere.',
    source: 'Data: <a href="https://www.kaggle.com/datasets/taeefnajib/used-car-price-prediction-dataset">Used Car Price Prediction Dataset</a> by Taeef Najib, 4,009 listings, <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>, shortened here. Its author mixed real listings with synthetic ones and did not mark which are which.',
    broken: 'The model did not load.', again: 'Try again', to: 'to',
  },
  uk: {
    name: 'Ціна вживаного авто', code: 'Код на GitHub', question: 'Скільки коштує це авто?', title: 'Скільки коштує це авто?',
    brand: 'Марка', model: 'Модель', year: 'Рік', yearSlider: 'Рік, повзунок', miles: 'Пробіг', milesSlider: 'Пробіг, повзунок', mi: 'миль',
    engine: 'Двигун', gearbox: 'Коробка', automatic: 'Автомат', manual: 'Механіка', accidents: 'Аварії', none: 'Не було', some: 'Були',
    test: 'Перевірити на новому оголошенні', why: 'Що вплинуло на ціну', chart: 'Ціна залежно від пробігу й року', similar: 'Схожі оголошення', trust: 'Наскільки цьому вірити',
    yearHint: (a, b) => a === b ? `у даних лише ${a}` : `від ${a} до ${b}`, milesHint: n => `${num(Math.round(n * 1.609344 / 100) * 100)} км`,
    mileage: n => `${num(n)}\u00a0${plural(n, 'миля', 'милі', 'миль')}`,
    liters: v => `${v.toFixed(1).replace('.', ',')}\u00a0л`, cyl: n => `${n}\u00a0${plural(n, 'циліндр', 'циліндри', 'циліндрів')}`, hp: n => `${n}\u00a0к.\u00a0с.`, noEngine: 'В оголошеннях не вказано',
    fuel: { 'Flex fuel': 'бензин або етанол', Hybrid: 'гібрид', 'Plug-in hybrid': 'гібрид із зарядкою', Diesel: 'дизель', Electric: 'Електричний', Hydrogen: 'Водневий' },
    low: 'нижня межа', high: 'верхня межа', dots: 'Сірі точки: схожі оголошення, список нижче.',
    range: 'У такий діапазон потрапляють вісім із десяти цін продавців.',
    few: n => n === 0 ? '<b>Схожих оголошень немає.</b> Модель спирається на марку й двигун, тому діапазон ширший.' : `<b>Мало схожих: ${n}</b> у межах трьох років, тому діапазон ширший.`,
    doubt: 'Не варто вірити', apart: more => `<b>Цій оцінці не варто вірити.</b> Усі оголошення цієї моделі тих років ${more ? 'дорожчі за верхню' : 'дешевші за нижню'} межу діапазону.`,
    spoken: (car, price, low, high) => `${car}: ${price}, діапазон від ${low} до ${high}`,
    checked: (price, off, inside) => `Продавець просив <i></i><b>${price}</b>. Оцінка ${off}, ціна продавця <b>${inside ? 'в межах діапазону' : 'поза діапазоном'}</b>. Це оголошення відклали ще до навчання.`,
    over: p => `на ${p}% вища`, under: p => `на ${p}% нижча`, same: 'така сама',
    start: 'Середнє авто в наборі', end: 'Це авто',
    parts: { model: 'Модель', year: 'Рік', miles: 'Пробіг', engine: 'Двигун', gearbox: 'Коробка', accident: 'Аварії' },
    accidentIs: v => v ? 'Була щонайменше одна' : 'Не повідомляли', hadAccident: 'була аварія',
    chartSub: (year, a, b) => `Решта ознак така, як у формі. Зафарбована смуга: діапазон для ${year} року, точки: оголошення цієї моделі ${a}–${b} років. Виберіть місце на графіку, щоб задати пробіг.`,
    chartLabel: (car, a, b, m) => `${car}: ${a} без пробігу, ${b}, якщо пробіг ${m}.`,
    similarSub: n => n ? `Найближчі за роком, пробігом і двигуном. Оголошень цієї моделі в наборі: ${n}. Виберіть будь-яке, щоб заповнити форму.` : 'Інших оголошень цієї моделі в наборі немає.',
    trustSub: s => `До навчання ми відклали ${s.cars} оголошень. Для половини з них оцінка відрізняється від ціни продавця не більше ніж на ${String(s.median).replace('.', ',')}%.`,
    trustHead: ['Ціна продавця', 'Оголошень', 'Типова похибка', 'У діапазоні'], tiers: (a, b) => [`До ${a}`, `${a}–${b}`, `Понад ${b}`], all: 'Усі',
    about: 'Це навчальний проєкт, а не оцінка вартості. Він знає ціни оголошень на ринку США 2023 року, у доларах США, і нічого не знає про стан конкретного авто. Модель працює у вашому браузері й нічого нікуди не надсилає.',
    source: 'Дані: <a href="https://www.kaggle.com/datasets/taeefnajib/used-car-price-prediction-dataset">Used Car Price Prediction Dataset</a>, автор Taeef Najib, 4009 оголошень, <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>, тут скорочено. Автор набору змішав справжні оголошення із синтетичними й не позначив, які з них які.',
    broken: 'Модель не завантажилася.', again: 'Спробувати ще раз', to: 'до',
  },
}

let lang = 'en', t = TEXT.en
let model, data                 // the trees; the listings as columns: brand, model, trim, year, miles, engine, manual, accident, price, unseen
let car = {}                    // what the form says: brand, model, year, miles, engine (a number in data.engines), manual, accident
let testing = null              // the set-aside listing on screen, if the button brought it here

const plural = (n, one, few, many) => ({ one, few }[new Intl.PluralRules('uk').select(n)] ?? many)
const num = n => n.toLocaleString(lang === 'uk' ? 'uk-UA' : 'en-US')
const hundreds = v => Math.round(v / 100) * 100
const cash = v => lang === 'uk' ? `${num(v)}\u00a0$` : `$${num(v)}`
const usd = v => cash(hundreds(v))
const signed = v => (v < 0 ? '\u2212' : '+') + cash(Math.abs(v))
const el = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e }
const place = (e, share) => { e.style.left = `${share * 100}%`; return e }

// ------------------------------------------------------------------------------------------- what the data allows
const rowsOf = (brand, name) => data.rows.filter(i => data.brands[data.brand[i]] === brand && data.models[data.model[i]] === name)
const span = list => [Math.min(...list), Math.max(...list)]
const near = (rows, year) => rows.filter(i => Math.abs(data.year[i] - year) <= 3)

/** Engines that this model had in cars of about that year. If there were none, those of the closest year. */
function enginesFor(rows, year) {
  const found = new Map()
  for (const i of rows) {
    const e = found.get(data.engine[i]) ?? { id: data.engine[i], from: 9999, to: 0, count: 0 }
    e.from = Math.min(e.from, data.year[i]); e.to = Math.max(e.to, data.year[i]); e.count++
    found.set(e.id, e)
  }
  const gap = e => Math.max(e.from - year, year - e.to, 0)
  const all = [...found.values()], limit = Math.max(1, Math.min(...all.map(gap)))
  return all.filter(e => gap(e) <= limit).sort((a, b) => gap(a) - gap(b) || b.count - a.count)
}

function engineName(id) {
  const [liters, cyl, hp, fuel] = data.engines[id], parts = []
  if (fuel === 'Electric' || fuel === 'Hydrogen') parts.push(t.fuel[fuel])
  if (liters) parts.push(t.liters(liters))
  if (cyl) parts.push(t.cyl(cyl))
  if (hp) parts.push(t.hp(hp))
  if (parts.length && t.fuel[fuel] && fuel !== 'Electric' && fuel !== 'Hydrogen') parts.push(t.fuel[fuel])
  return parts.join(', ') || t.noEngine
}

const asCar = c => { const [liters, cyl, hp, fuel] = data.engines[c.engine]; return { ...c, liters, cyl, hp, fuel } }
const listing = i => ({ brand: data.brands[data.brand[i]], model: data.models[data.model[i]], year: data.year[i], miles: data.miles[i], engine: data.engine[i], manual: data.manual[i], accident: data.accident[i] })

/** Moves every choice that the data has never seen to the closest one it has. */
function settle() {
  const names = Object.keys(data.tree[car.brand])
  if (!names.includes(car.model)) car.model = names.reduce((a, b) => data.tree[car.brand][b] > data.tree[car.brand][a] ? b : a)
  const rows = rowsOf(car.brand, car.model), [from, to] = span(rows.map(i => data.year[i]))
  car.year = Math.min(to, Math.max(from, car.year))
  car.miles = Math.min(400000, Math.max(0, car.miles))
  const engines = enginesFor(rows, car.year)
  if (!engines.some(e => e.id === car.engine)) car.engine = engines[0].id
  const boxes = new Set(rows.filter(i => data.engine[i] === car.engine).map(i => data.manual[i]))
  if (!boxes.has(car.manual)) car.manual = +!car.manual
  return { rows, from, to, engines, boxes }
}

// ------------------------------------------------------------------------------------------- the form
const options = (select, items, value) => {
  select.replaceChildren(...items.map(([v, label]) => new Option(label, v)))
  select.value = value
}
const slide = (input, value) => { input.value = value; input.style.setProperty('--at', `${(input.value - input.min) / (input.max - input.min || 1) * 100}%`) }
const sortNames = names => names.sort((a, b) => a.localeCompare(b, 'en', { numeric: true }))

function showForm({ from, to, engines, boxes }) {
  options($('brand'), sortNames(Object.keys(data.tree)).map(b => [b, b]), car.brand)
  options($('model'), sortNames(Object.keys(data.tree[car.brand])).map(m => [m, m]), car.model)
  options($('engine'), engines.map(e => [e.id, engineName(e.id)]), car.engine)
  Object.assign($('year-range'), { min: from, max: to, disabled: from === to })
  slide($('year-range'), car.year)
  slide($('miles-range'), car.miles)
  if (document.activeElement !== $('year')) $('year').value = car.year
  if (document.activeElement !== $('miles')) $('miles').value = num(car.miles)
  $('year-hint').textContent = t.yearHint(from, to)
  $('miles-hint').textContent = t.milesHint(car.miles)
  for (const input of document.querySelectorAll('[name=manual]')) { input.checked = +input.value === car.manual; input.disabled = !boxes.has(+input.value) }
  for (const input of document.querySelectorAll('[name=accident]')) input.checked = +input.value === car.accident
}

// ------------------------------------------------------------------------------------------- the answer
let shown = 0, frame = 0
function showPrice(value) {
  const from = shown || value, start = performance.now(), put = v => {
    shown = v
    const text = usd(v)
    for (const e of [$('price'), $('dock-price')]) e.textContent = text
    $('price').style.setProperty('--chars', Math.max(7, text.length))
  }
  cancelAnimationFrame(frame)
  if (matchMedia('(prefers-reduced-motion: reduce)').matches || document.hidden) return put(value)
  const step = now => { const k = Math.min(1, (now - start) / 150); put(from + (value - from) * (1 - (1 - k) ** 3)); if (k < 1) frame = requestAnimationFrame(step) }
  frame = requestAnimationFrame(step)
}

function closest(rows) {
  const hp = i => data.engines[data.engine[i]][2], mine = data.engines[car.engine][2]
  const gap = i => Math.abs(data.year[i] - car.year) / 3 + Math.abs(data.miles[i] - car.miles) / 25000 + (hp(i) && mine ? Math.abs(Math.log(hp(i) / mine)) * 5 : data.engine[i] === car.engine ? 0 : .7)
    + (data.accident[i] !== car.accident) * .3 + (data.manual[i] !== car.manual) * .3
  return rows.filter(i => i !== testing).map(i => [gap(i), i]).sort((a, b) => a[0] - b[0]).slice(0, 5).map(([, i]) => i)
}

/** Highlights one listing everywhere it is drawn. */
const point = (i, on) => document.querySelectorAll(`[data-listing="${i}"]`).forEach(e => e.classList.toggle('on', on))

function showScale({ low, high, price }, similar) {
  const prices = similar.map(i => data.price[i]), asked = testing === null ? [] : [data.price[testing]], pad = (high - low) * .35
  const from = Math.max(0, Math.min(low - pad, ...prices.filter(p => p > low - 3 * pad), ...asked)), to = Math.max(high + pad, ...prices.filter(p => p < high + 3 * pad), ...asked)
  const at = v => .02 + .96 * (v - from) / (to - from)
  const box = $('scale')
  if (!box.children.length) box.append(el('div', { className: 'band' }), el('div', { className: 'here' }), el('div', { className: 'end lower' }), el('div', { className: 'end upper' }))
  box.querySelectorAll('.dot, .asked').forEach(e => e.remove())
  const [band, here, lower, upper] = box.children
  place(band, at(low)).style.width = `${(at(high) - at(low)) * 100}%`
  place(here, at(price))
  place(lower, at(low)).replaceChildren(usd(low), el('small', { textContent: t.low }))
  place(upper, at(high)).replaceChildren(usd(high), el('small', { textContent: t.high }))
  for (const i of similar) if (data.price[i] >= from && data.price[i] <= to) {
    const dot = place(el('div', { className: 'dot', title: `${cash(data.price[i])}, ${data.year[i]} ${data.models[data.model[i]]}` }), at(data.price[i]))
    dot.dataset.listing = i
    box.append(dot)
  }
  for (const v of asked) box.append(place(el('div', { className: 'asked' }), at(v)))
}

const WHY = ['start', 'model', 'engine', 'year', 'miles', 'accident', 'gearbox', 'end']      // a fixed order: rows must not jump while a slider moves
function showWhy() {
  const { start, price, parts } = model.explain(asCar(car)), first = hundreds(start), last = hundreds(price)
  const dollars = Object.fromEntries(parts.map(p => [p.name, hundreds(p.dollars)])), biggest = Object.keys(dollars).reduce((a, b) => Math.abs(dollars[b]) > Math.abs(dollars[a]) ? b : a)
  dollars[biggest] += last - first - Object.values(dollars).reduce((a, b) => a + b, 0)      // rounding must not break the sum
  const detail = { model: `${car.brand} ${car.model}`, year: car.year, miles: t.mileage(car.miles), engine: engineName(car.engine), gearbox: car.manual ? t.manual : t.automatic, accident: t.accidentIs(car.accident) }
  let sum = first
  const steps = WHY.map(name => name === 'start' ? [first, first] : name === 'end' ? [last, last] : [sum, sum += dollars[name]])
  const [low, high] = span(steps.flat()), share = v => .01 + .98 * (v - low) / (high - low || 1)
  const box = $('why')
  if (!box.children.length) box.append(...WHY.map(name => el('li', { className: dollars[name] === undefined ? 'total' : '' },
    el('span', { className: 'what' }), el('span', { className: 'track' }, el('i')), el('span', { className: 'money' }))))
  WHY.forEach((name, k) => {
    const [what, track, money] = box.children[k].children, [from, to] = steps[k], bar = place(track.firstChild, share(Math.min(from, to)))
    bar.style.width = `${(share(Math.max(from, to)) - share(Math.min(from, to))) * 100}%`
    bar.className = name === 'start' ? 'start' : name === 'end' ? 'this' : to < from ? 'down' : 'up'
    what.replaceChildren(t.parts[name] ?? t[name], ...detail[name] ? [el('small', { textContent: detail[name] })] : [])
    money.textContent = name in dollars ? signed(dollars[name]) : cash(to)
  })
}

function showSimilar(similar, total) {
  $('similar-sub').textContent = t.similarSub(total)
  $('similar').replaceChildren(...similar.map(i => {
    const b = el('button', { type: 'button' }, el('b', { textContent: `${data.year[i]} ${data.trims[data.trim[i]]}` }), el('b', { className: 'cost', textContent: cash(data.price[i]) }),
      el('span', { textContent: [t.mileage(data.miles[i]), engineName(data.engine[i]), data.accident[i] ? t.hadAccident : ''].filter(Boolean).join(' · ') }))
    b.onclick = () => { testing = null; car = listing(i); update(); $('car').scrollIntoView({ block: 'center' }) }
    b.onpointerenter = b.onfocus = () => point(i, true)
    b.onpointerleave = b.onblur = () => point(i, false)
    return el('li', {}, b)
  }))
}

// ------------------------------------------------------------------------------------------- the chart
const curves = new Map()
let chart                       // what the pointer needs: scales and the function that prices a mileage
const NS = 'http://www.w3.org/2000/svg'
const svg = (tag, attrs, ...kids) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); e.append(...kids); return e }

function step(top, parts) {
  const raw = top / parts, unit = 10 ** Math.floor(Math.log10(raw))
  return [1, 2, 2.5, 5, 10].find(k => k * unit >= raw) * unit
}

function showChart({ rows, from, to }) {
  const box = $('chart'), W = box.clientWidth, H = box.clientHeight, left = 52, right = 48, bottom = 28, top = 12
  const maxMiles = car.miles > 200000 ? 400000 : car.miles > 150000 ? 200000 : 150000, points = 61, stop = i => i * maxMiles / (points - 1)
  const oldest = Math.max(from, car.year - 4), newest = Math.min(to, car.year + 4), other = [...new Set([oldest, newest])].filter(y => y !== car.year)
  const curve = year => {                 // moving along the mileage does not change the curves, so they are kept
    const key = JSON.stringify([car.brand, car.model, year, car.engine, car.manual, car.accident, maxMiles])
    if (!curves.has(key)) { if (curves.size > 60) curves.clear(); curves.set(key, Array.from({ length: points }, (_, i) => model.predict(asCar({ ...car, year, miles: stop(i) })))) }
    return curves.get(key)
  }
  const mine = curve(car.year), others = other.map(year => ({ year, line: curve(year) }))
  const highest = Math.max(...mine.map(p => p.high), ...others.map(o => o.line[0].price)), gap = step(highest, 4), maxPrice = Math.ceil(highest / gap) * gap
  const x = m => left + m / maxMiles * (W - left - right), y = p => H - bottom - Math.min(1, p / maxPrice) * (H - bottom - top)
  const dots = (line, key) => line.map((p, i) => `${x(stop(i)).toFixed(1)} ${y(p[key]).toFixed(1)}`)
  const path = line => `M${dots(line, 'price').join('L')}`
  const parts = []
  for (let v = 0; v <= maxPrice; v += gap) parts.push(svg('line', { class: 'grid', x1: left, x2: W - right, y1: y(v), y2: y(v) }), svg('text', { x: left - 8, y: y(v) + 4, 'text-anchor': 'end' }, short(v)))
  for (let m = 0; m <= maxMiles; m += maxMiles / (W < 500 ? 2 : maxMiles === 150000 ? 3 : 4)) parts.push(svg('text', { x: x(m), y: H - 6, 'text-anchor': m ? m === maxMiles ? 'end' : 'middle' : 'start' }, m ? t.mileage(m) : '0'))
  parts.push(svg('path', { class: 'area', d: `M${[...dots(mine, 'high'), ...dots(mine, 'low').reverse()].join('L')}Z` }))
  for (const i of rows) if (data.miles[i] <= maxMiles && data.price[i] <= maxPrice && data.year[i] >= oldest && data.year[i] <= newest) parts.push(svg('circle', { class: 'listing', cx: x(data.miles[i]), cy: y(data.price[i]), r: 4.5, 'data-listing': i }))
  for (const o of others) parts.push(svg('path', { d: path(o.line) }))
  parts.push(svg('path', { class: 'this', d: path(mine) }))
  // Year names at the right end, pushed apart when the lines end close together
  const names = [...others.map(o => ({ year: o.year, y: y(o.line.at(-1).price) })), { year: car.year, y: y(mine.at(-1).price), mine: true }].sort((a, b) => a.y - b.y)
  for (let i = 1; i < names.length; i++) names[i].y = Math.max(names[i].y, names[i - 1].y + 17)
  const spill = names.at(-1).y - (H - bottom - 2)
  if (spill > 0) for (let i = names.length - 1, limit = H - bottom - 2; i >= 0; i--, limit -= 17) names[i].y = Math.min(names[i].y, limit)
  for (const n of names) parts.push(svg('text', { class: n.mine ? 'year this' : 'year', x: W - right + 8, y: n.y + 5 }, n.year))
  const now = model.predict(asCar(car))
  parts.push(svg('circle', { class: 'now', cx: x(car.miles), cy: y(now.price), r: 9 }))
  const label = t.chartLabel(`${car.year} ${car.brand} ${car.model}`, usd(mine[0].price), usd(mine.at(-1).price), t.mileage(maxMiles))
  $('chart-sub').textContent = t.chartSub(car.year, oldest, newest)
  box.replaceChildren(svg('svg', { role: 'img', 'aria-label': label }, ...parts), el('div', { className: 'tip' }))
  chart = { x, y, left, right, W, H, bottom, top, maxMiles }
}
const short = v => v === 0 ? cash(0) : lang === 'uk' ? (v >= 1e6 ? `${num(v / 1e6)} млн` : `${num(v / 1000)} тис.`) : v >= 1e6 ? `$${v / 1e6}M` : `$${v / 1000}k`

const milesAt = e => {
  const share = (e.clientX - $('chart').getBoundingClientRect().left - chart.left) / (chart.W - chart.left - chart.right)
  return Math.round(Math.min(1, Math.max(0, share)) * chart.maxMiles / 1000) * 1000
}
function hover(e) {
  if (!chart) return
  const miles = milesAt(e), p = model.predict(asCar({ ...car, miles })), tip = $('chart').querySelector('.tip'), draw = $('chart').querySelector('svg')
  draw.querySelector('.cross')?.remove()
  draw.append(svg('line', { class: 'cross', x1: chart.x(miles), x2: chart.x(miles), y1: chart.top, y2: chart.H - chart.bottom }))
  tip.replaceChildren(el('b', { textContent: usd(p.price) }), t.mileage(miles), el('br'), `${usd(p.low)} ${t.to} ${usd(p.high)}`)
  tip.classList.add('on')
  const right = chart.x(miles) + 12 + tip.offsetWidth > chart.W
  tip.style.transform = `translate(${chart.x(miles) + (right ? -12 - tip.offsetWidth : 12)}px, ${chart.top}px)`
}
const leave = () => { $('chart').querySelector('.tip')?.classList.remove('on'); $('chart').querySelector('.cross')?.remove() }

// ------------------------------------------------------------------------------------------- everything together
function showTrust() {
  const { score } = data, pct = v => `${lang === 'uk' ? String(v).replace('.', ',') : v}%`, names = t.tiers(usd(score.limits[0]), usd(score.limits[1]))
  $('trust-sub').textContent = t.trustSub(score)
  const line = (name, s) => el('tr', {}, el('th', { scope: 'row', textContent: name }), el('td', { textContent: num(s.cars) }), el('td', { textContent: pct(s.median) }), el('td', { textContent: pct(s.inside) }))
  $('trust').replaceChildren(el('thead', {}, el('tr', {}, ...t.trustHead.map(h => el('th', { scope: 'col', textContent: h })))), el('tbody', {}, ...score.tiers.map((s, i) => line(names[i], s)), line(t.all, score)))
}

let speak
function update() {
  const known = settle(), answer = model.predict(asCar(car)), others = known.rows.filter(i => i !== testing), similar = closest(known.rows), name = `${car.year} ${car.brand} ${car.model}`
  showForm(known)
  $('car').replaceChildren(name, el('small', { textContent: testing === null ? `${t.mileage(car.miles)} · ${engineName(car.engine)}` : `${data.trims[data.trim[testing]]} · ${t.mileage(car.miles)}` }))
  showPrice(answer.price)
  showScale(answer, similar)
  const around = near(others, car.year).length, asks = near(similar, car.year).map(i => data.price[i]), above = asks.length && Math.min(...asks) > answer.high, below = asks.length && Math.max(...asks) < answer.low
  $('note').innerHTML = [above || below ? t.apart(above) : around < 5 ? t.few(around) : t.range, $('scale').querySelector('.dot') ? t.dots : ''].join(' ')
  $('dock-car').textContent = name
  $('dock-range').textContent = above || below ? t.doubt : `${usd(answer.low)} ${t.to} ${usd(answer.high)}`
  $('checked').hidden = testing === null
  if (testing !== null) {
    const asked = data.price[testing], off = Math.round((answer.price / asked - 1) * 100)
    $('checked').innerHTML = t.checked(cash(asked), off ? (off > 0 ? t.over(off) : t.under(-off)) : t.same, asked >= answer.low && asked <= answer.high)
  }
  showWhy()
  showChart(known)
  showSimilar(similar, others.length)
  clearTimeout(speak)
  speak = setTimeout(() => { $('spoken').textContent = t.spoken(name, usd(answer.price), usd(answer.low), usd(answer.high)) }, 700)
}

const change = part => { testing = null; Object.assign(car, part); update() }
const digits = input => Number(input.value.replace(/\D/g, ''))

function listen() {
  $('brand').onchange = e => change({ brand: e.target.value })
  $('model').onchange = e => change({ model: e.target.value })
  $('engine').onchange = e => change({ engine: +e.target.value })
  $('year-range').oninput = e => change({ year: +e.target.value })
  $('miles-range').oninput = e => change({ miles: +e.target.value })
  $('miles').oninput = e => change({ miles: digits(e.target) })
  $('year').oninput = e => { if (digits(e.target) >= +$('year-range').min && digits(e.target) <= +$('year-range').max) change({ year: digits(e.target) }) }
  $('year').onchange = e => { if (e.target.value) change({ year: digits(e.target) || car.year }); e.target.value = car.year }
  $('year').onblur = $('miles').onblur = () => { $('year').value = car.year; $('miles').value = num(car.miles) }
  for (const name of ['manual', 'accident']) document.querySelectorAll(`[name=${name}]`).forEach(i => { i.onchange = () => change({ [name]: +i.value }) })
  $('form').onsubmit = e => e.preventDefault()
  $('test').onclick = () => {
    const rest = data.rows.filter(i => data.unseen[i] && i !== testing)
    testing = rest[Math.floor(Math.random() * rest.length)]
    car = listing(testing)
    update()
    if (matchMedia('(max-width: 860px)').matches) $('car').scrollIntoView({ block: 'start' })
  }
  $('dock').onclick = () => $('car').scrollIntoView({ block: 'start' })
  $('chart').onpointermove = hover
  $('chart').onpointerleave = leave
  $('chart').onclick = e => change({ miles: milesAt(e) })
  new ResizeObserver(() => { if (chart && chart.W !== $('chart').clientWidth) showChart(settle()) }).observe($('chart'))
  new IntersectionObserver(([e]) => $('dock').classList.toggle('away', e.isIntersecting || e.boundingClientRect.top < 0)).observe($('price'))
}

function speakLanguage(next) {
  lang = next; t = TEXT[next]
  document.documentElement.lang = next
  document.title = t.title
  document.querySelectorAll('[data-t]').forEach(e => { e.textContent = t[e.dataset.t] })
  document.querySelectorAll('[data-lang]').forEach(b => b.setAttribute('aria-pressed', b.dataset.lang === next))
  document.querySelector('.lang').setAttribute('aria-label', next === 'uk' ? 'Мова' : 'Language')
  $('about').textContent = t.about
  $('source').innerHTML = t.source
  try { localStorage.setItem('car-price-language', next) } catch { /* private mode: the choice lasts until the page closes */ }
  if (model) { update(); showTrust() }
}

async function start() {
  const get = async name => { const r = await fetch(name); if (!r.ok) throw new Error(`${name}: ${r.status}`); return r.json() }
  try {
    const [trees, cars] = await Promise.all([get('model.json'), get('cars.json')])
    data = { ...cars, score: trees.score, rows: cars.price.map((_, i) => i), tree: {} }
    for (const i of data.rows) { const names = data.tree[data.brands[data.brand[i]]] ??= {}, name = data.models[data.model[i]]; names[name] = (names[name] ?? 0) + 1 }
    model = createModel(trees)
    car = { brand: 'Ford', model: 'F-150', year: 2019, miles: 45000, engine: -1, manual: 0, accident: 0 }
    document.querySelectorAll('#form :disabled').forEach(e => { e.disabled = false })
    listen()
    update()
    showTrust()
    $('dock').hidden = false
  } catch (error) {
    console.error(error)
    $('price').replaceChildren()
    $('note').replaceChildren(el('b', { textContent: t.broken }), ' ', el('button', { type: 'button', className: 'main-button', textContent: t.again, onclick: () => location.reload() }))
  }
  $('result').removeAttribute('aria-busy')
}

document.querySelectorAll('[data-lang]').forEach(b => { b.onclick = () => speakLanguage(b.dataset.lang) })
let saved
try { saved = localStorage.getItem('car-price-language') } catch { /* private mode */ }
speakLanguage(saved === 'uk' ? 'uk' : 'en')
start()

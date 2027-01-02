import { createModel } from './model.js'
import { closest, fromLink, judge, milesAxis, priceAxis, readNumber, scaleOf, toLink } from './facts.js'

const $ = id => document.getElementById(id)
const TEXT = {
  en: {
    name: 'Used car price', code: 'Code on GitHub', question: 'What is this car worth?', title: 'What is this car worth?',
    brand: 'Make', model: 'Model', year: 'Year', yearSlider: 'Year, slider', miles: 'Mileage', milesSlider: 'Mileage, slider', mi: 'mi',
    engine: 'Engine', gearbox: 'Gearbox', automatic: 'Automatic', manual: 'Manual', accidents: 'Reported accidents', none: 'None', some: '1 or more',
    test: 'Test it on a listing it never saw', why: 'What moved the price', chart: 'Price by mileage and year', similar: 'Similar listings', trust: 'How far to trust it',
    yearHint: (a, b) => a === b ? `only ${a} in the data` : `${a} to ${b}`, milesHint: () => '', milesLimit: n => `from 0 to ${num(n)}`, onlyBox: manual => manual ? 'manual only' : 'automatic only',
    mileage: n => `${num(n)}\u00a0${n === 1 ? 'mile' : 'miles'}`,
    liters: v => `${v.toFixed(1)}\u00a0L`, cyl: n => `${n}\u00a0cylinders`, hp: n => `${n}\u00a0hp`, noEngine: 'Not stated in the listings', someEngine: 'engine not stated',
    fuel: { 'Flex fuel': 'flex fuel', Hybrid: 'hybrid', 'Plug-in hybrid': 'plug-in hybrid', Diesel: 'diesel', Electric: 'Electric', Hydrogen: 'Hydrogen' },
    low: 'low', high: 'high', dots: (off, years) => `Grey dots are the similar listings below${years ? ', other years included' : ''}.${off ? ` ${off} of them ${off === 1 ? 'is' : 'are'} off the scale.` : ''}`,
    range: 'Eight out of ten asking prices fall inside a range like this.',
    few: (n, year, other) => `<b>${n ? `Only ${n}` : 'No'} ${other ? 'other ' : ''}${n === 1 ? 'listing' : 'listings'} of this model within three years of ${year}.</b> With so few, an estimate is usually less accurate.`,
    closest: above => `<b>All five similar listings ask ${above ? 'more' : 'less'} than this range,</b> but not every listing of this model does.`,
    doubt: 'The listings say otherwise',
    apart: ({ count, above, years: [a, b], edge }, other) => `${count === 1 ? 'The only' : count === 2 ? 'Both' : `All ${count}`} ${other ? 'other ' : ''}${count === 1 ? 'listing' : 'listings'} of this model from ${a === b ? a : `${a} to ${b}`} ${count === 1 ? `asks ${cash(edge)}.` : `ask ${above ? 'more' : 'less'} than the range, ${above ? `${cash(edge)} at the least` : `${cash(edge)} at the most`}.`}`,
    spoken: (car, price, low, high) => `${car}: ${price}, range from ${low} to ${high}`,
    checked: (price, off, inside) => `The seller asked <i></i><b>${price}</b>. The estimate is ${off} and the asking price is <b>${inside ? 'inside' : 'outside'} the range</b>. This listing was set aside before training.`,
    over: p => `${p}% higher`, under: p => `${p}% lower`, same: 'the same',
    start: 'Where the model starts', startIs: 'before it knows the car', end: 'This car',
    parts: { model: 'Model', year: 'Year', miles: 'Mileage', engine: 'Engine', gearbox: 'Gearbox', accident: 'Accidents' },
    accidentIs: v => v ? '1 or more reported' : 'None reported', hadAccident: 'accident\u00a0reported',
    chartSub: (year, a, b) => `Everything else stays as in the form. The shaded band is the range for ${year}, the dots are listings of this model from ${a === b ? a : `${a} to ${b}`}. Choose a point to set the mileage.`,
    chartOver: (n, price) => n === 1 ? ` The triangle at the top is a listing for ${price}.` : ` The triangles at the top are ${n} listings above ${price}.`,
    chartLabel: (car, a, b, m) => `${car}: ${a} with no mileage, ${b} with ${m}.`,
    similarSub: (n, other) => n === 0 ? 'There are no other listings of this model in the data.' : n === 1 ? `The only ${other ? 'other ' : ''}listing of this model in the data. Choose it to fill in the form.` : `The closest in year, mileage and engine out of ${n} ${other ? 'other ' : ''}listings of this model. Choose one to fill in the form.`,
    trustSub: s => `Before training, ${s.cars} listings were set aside. Half of the estimates for them are within ${s.median}% of the asking price.`,
    trustHead: ['Asking price', 'Listings', 'Typical error', 'Inside the range'], tiers: (a, b) => [`Under ${short(a)}`, `${short(a)} to ${short(b)}`, `Over ${short(b)}`], all: 'All',
    about: 'A study project, not an appraisal. It knows asking prices from the US market in 2023, in US dollars, and nothing about the condition of a particular car. The model runs in your browser and sends nothing anywhere.',
    source: 'Data: <a href="https://www.kaggle.com/datasets/taeefnajib/used-car-price-prediction-dataset">Used Car Price Prediction Dataset</a> by Taeef Najib, 4,009 listings, <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>, shortened here. Its author mixed real listings with synthetic ones and did not mark which are which.',
    loading: 'Loading the model…', broken: 'The model did not load.', brokenWhy: 'Check the connection and try again.', again: 'Try again', to: 'to',
  },
  uk: {
    name: 'Ціна вживаного авто', code: 'Код на GitHub', question: 'Скільки коштує це авто?', title: 'Скільки коштує це авто?',
    brand: 'Марка', model: 'Модель', year: 'Рік', yearSlider: 'Рік, повзунок', miles: 'Пробіг', milesSlider: 'Пробіг, повзунок', mi: 'миль',
    engine: 'Двигун', gearbox: 'Коробка', automatic: 'Автомат', manual: 'Механіка', accidents: 'Аварії за оголошенням', none: 'Немає', some: 'Були',
    test: 'Перевірити на авто, якого модель не бачила', why: 'Що вплинуло на ціну', chart: 'Ціна залежно від пробігу й року', similar: 'Схожі оголошення', trust: 'Наскільки цьому вірити',
    yearHint: (a, b) => a === b ? `у даних лише ${a}` : `від ${a} до ${b}`, milesHint: n => `${num(Math.round(n * 1.609344 / 100) * 100)} км`, milesLimit: n => `від 0 до ${num(n)}`, onlyBox: manual => manual ? 'лише механіка' : 'лише автомат',
    mileage: n => `${num(n)}\u00a0${plural(n, 'миля', 'милі', 'миль')}`,
    liters: v => `${v.toFixed(1).replace('.', ',')}\u00a0л`, cyl: n => `${n}\u00a0${plural(n, 'циліндр', 'циліндри', 'циліндрів')}`, hp: n => `${n}\u00a0к.\u00a0с.`, noEngine: 'В оголошеннях не вказано', someEngine: 'двигун не вказано',
    fuel: { 'Flex fuel': 'бензин або етанол', Hybrid: 'гібрид', 'Plug-in hybrid': 'гібрид із зарядкою', Diesel: 'дизель', Electric: 'Електричний', Hydrogen: 'Водневий' },
    low: 'нижня межа', high: 'верхня межа', dots: (off, years) => `Сірі точки: схожі оголошення зі списку нижче${years ? ', зокрема інших років' : ''}.${off ? ` ${off} з них не ${plural(off, 'вмістилося', 'вмістилися', 'вмістилися')} на шкалі.` : ''}`,
    range: 'У такий діапазон потрапляють вісім із десяти цін продавців.',
    few: (n, year, other) => `<b>${n ? `Лише ${n} ${other ? plural(n, 'інше ', 'інші ', 'інших ') : ''}оголошення` : `Немає ${other ? 'інших ' : ''}оголошень`} цієї моделі в межах трьох років від ${year}-го.</b> Коли їх так мало, оцінка зазвичай менш точна.`,
    closest: above => `<b>Усі п’ять схожих оголошень ${above ? 'дорожчі' : 'дешевші'} за цей діапазон,</b> але не всі оголошення цієї моделі такі ${above ? 'дорогі' : 'дешеві'}.`,
    doubt: 'Оголошення кажуть інше',
    apart: ({ count, above, years: [a, b], edge }, other) => `${count === 1 ? `Єдине ${other ? 'інше ' : ''}оголошення` : `${count === 2 ? 'Обидва' : `Усі ${count}`} ${other ? plural(count, 'інше ', 'інші ', 'інших ') : ''}${plural(count, 'оголошення', 'оголошення', 'оголошень')}`} цієї моделі за ${a === b ? `${a} рік` : `${a}–\u2060${b} роки`}${count === 1 ? `: ${cash(edge)}.` : ` ${above ? 'дорожчі' : 'дешевші'} за діапазон: ${above ? 'найменша' : 'найбільша'} ціна ${cash(edge)}.`}`,
    spoken: (car, price, low, high) => `${car}: ${price}, діапазон від ${low} до ${high}`,
    checked: (price, off, inside) => `Продавець просив <i></i><b>${price}</b>. Оцінка ${off}, ціна продавця <b>${inside ? 'в межах діапазону' : 'поза діапазоном'}</b>. Це оголошення відклали ще до навчання.`,
    over: p => `на ${p}% вища`, under: p => `на ${p}% нижча`, same: 'така сама',
    start: 'Звідки модель починає', startIs: 'ще нічого не знає про авто', end: 'Це авто',
    parts: { model: 'Модель', year: 'Рік', miles: 'Пробіг', engine: 'Двигун', gearbox: 'Коробка', accident: 'Аварії' },
    accidentIs: v => v ? 'За оголошенням були' : 'За оголошенням немає', hadAccident: 'була\u00a0аварія',
    chartSub: (year, a, b) => `Решта ознак така, як у формі. Зафарбована смуга: діапазон для ${year} року, точки: оголошення цієї моделі ${a === b ? `${a} року` : `${a}–\u2060${b} років`}. Виберіть місце на графіку, щоб задати пробіг.`,
    chartOver: (n, price) => n === 1 ? ` Трикутник угорі: оголошення за ${price}.` : ` Трикутники вгорі: ${n} ${plural(n, 'оголошення', 'оголошення', 'оголошень')}, дорожчі за ${price}.`,
    chartLabel: (car, a, b, m) => `${car}: ${a} без пробігу, ${b}, якщо пробіг ${m}.`,
    similarSub: (n, other) => n === 0 ? 'Інших оголошень цієї моделі в наборі немає.' : n === 1 ? `У наборі лише одне ${other ? 'інше ' : ''}оголошення цієї моделі. Виберіть його, щоб заповнити форму.` : `Найближчі за роком, пробігом і двигуном. ${other ? 'Інших оголошень' : 'Оголошень'} цієї моделі в наборі: ${n}. Виберіть будь-яке, щоб заповнити форму.`,
    trustSub: s => `До навчання ми відклали ${s.cars} оголошень. Для половини з них оцінка відрізняється від ціни продавця не більше ніж на ${String(s.median).replace('.', ',')}%.`,
    trustHead: ['Ціна продавця', 'Авто', 'Типова похибка', 'У\u00a0діапазоні'], tiers: (a, b) => [`До ${short(a)}`, `${num(a / 1000)}–${short(b)}`, `Понад ${short(b)}`], all: 'Усі',
    about: 'Це навчальний проєкт, а не оцінка вартості. Він знає ціни оголошень на ринку США 2023 року, у доларах США, і нічого не знає про стан конкретного авто. Модель працює у вашому браузері й нічого нікуди не надсилає.',
    source: 'Дані: <a href="https://www.kaggle.com/datasets/taeefnajib/used-car-price-prediction-dataset">Used Car Price Prediction Dataset</a>, автор Taeef Najib, 4009 оголошень, <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>, тут скорочено. Автор набору змішав справжні оголошення із синтетичними й не позначив, які з них які.',
    loading: 'Завантажуємо модель…', broken: 'Модель не завантажилася.', brokenWhy: 'Перевірте з’єднання і спробуйте ще раз.', again: 'Спробувати ще раз', to: 'до',
  },
}

let lang = 'en', t = TEXT.en
let model, data                 // the trees; the listings as columns: brand, model, trim, year, miles, engine, manual, accident, price, unseen
let car                         // what the form says: brand, model, year, miles, engine (a number in data.engines), manual, accident
let testing = null              // the set-aside listing on screen, if the button or the address brought it here
let home                        // the address of the first car, which needs no #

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
const MOST_MILES = 400000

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

function engineName(id, unknown = t.noEngine) {
  const [liters, cyl, hp, fuel] = data.engines[id], parts = []
  if (fuel === 'Electric' || fuel === 'Hydrogen') parts.push(t.fuel[fuel])
  if (liters) parts.push(t.liters(liters))
  if (cyl) parts.push(t.cyl(cyl))
  if (hp) parts.push(t.hp(hp))
  if (parts.length && t.fuel[fuel] && fuel !== 'Electric' && fuel !== 'Hydrogen') parts.push(t.fuel[fuel])
  return parts.join(', ') || unknown
}

const asCar = c => { const [liters, cyl, hp, fuel] = data.engines[c.engine]; return { ...c, liters, cyl, hp, fuel } }
const listing = i => ({ brand: data.brands[data.brand[i]], model: data.models[data.model[i]], year: data.year[i], miles: data.miles[i], engine: data.engine[i], manual: data.manual[i], accident: data.accident[i] })

/** Moves every choice that the data has never seen to the closest one it has. */
function settle() {
  const names = Object.keys(data.tree[car.brand])
  if (!names.includes(car.model)) car.model = names.reduce((a, b) => data.tree[car.brand][b] > data.tree[car.brand][a] ? b : a)
  const rows = rowsOf(car.brand, car.model), [from, to] = span(rows.map(i => data.year[i]))
  car.year = Math.min(to, Math.max(from, car.year))
  car.miles = Math.min(MOST_MILES, car.miles)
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
  wrong('year', false)
  wrong('miles', false)
  for (const input of document.querySelectorAll('[name=manual]')) { input.checked = +input.value === car.manual; input.disabled = !boxes.has(+input.value) }
  $('gearbox-hint').textContent = boxes.size === 1 ? t.onlyBox(car.manual) : ''
  for (const input of document.querySelectorAll('[name=accident]')) input.checked = +input.value === car.accident
}

/** Marks a field that holds something else than a number within its limits, and tells the limits. `limits` keeps them in sight when the field already has a good number again. */
function wrong(id, yes, limits = yes) {
  $(id).setAttribute('aria-invalid', yes)
  if (id === 'miles') $('miles-hint').textContent = limits ? t.milesLimit(MOST_MILES) : t.milesHint(car.miles)
}

/** A typed number. One that makes sense is priced at once. Anything else leaves the price alone and, on leaving the field, gives way to the closest number that does. */
function typed(id, limits) {
  const input = $(id), fits = v => v !== null && v >= limits()[0] && v <= limits()[1]
  input.oninput = () => {
    const v = readNumber(input.value), unfinished = input.value.trim().length < (id === 'year' ? 4 : 1)
    if (fits(v)) change({ [id]: v }); else wrong(id, !unfinished)
  }
  input.onchange = () => {
    const v = readNumber(input.value), odd = !fits(v) && input.value.trim() !== ''
    if (v !== null && odd) change({ [id]: v })
    input.value = id === 'year' ? car.year : num(car.miles)
    wrong(id, false, odd)
  }
  input.onblur = () => { input.value = id === 'year' ? car.year : num(car.miles) }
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

/** Highlights one listing everywhere it is drawn. */
const point = (i, on) => document.querySelectorAll(`[data-listing="${i}"]`).forEach(e => e.classList.toggle('on', on))

function showScale({ low, high, price }, similar) {
  const asked = testing === null ? null : data.price[testing], [from, to] = scaleOf({ low, high }, (asked === null ? similar : [...similar, testing]).map(i => data.price[i]))
  const at = v => .02 + .96 * (v - from) / (to - from)
  const box = $('scale')
  if (!box.children.length) box.append(el('div', { className: 'band' }), el('div', { className: 'here' }), el('div', { className: 'end lower' }), el('div', { className: 'end upper' }))
  box.querySelectorAll('.dot, .asked, .far').forEach(e => e.remove())
  const [band, here, lower, upper] = box.children
  place(band, at(low)).style.width = `${(at(high) - at(low)) * 100}%`
  place(here, at(price))
  for (const [end, v, name] of [[lower, low, t.low], [upper, high, t.high]]) {
    end.style.setProperty('--at', `${at(v) * 100}%`)
    end.replaceChildren(usd(v), el('small', { textContent: name }))
  }
  for (const i of similar) if (data.price[i] >= from && data.price[i] <= to) {
    const dot = place(el('div', { className: 'dot', title: `${cash(data.price[i])}, ${data.year[i]} ${data.models[data.model[i]]}` }), at(data.price[i]))
    dot.dataset.listing = i
    box.append(dot)
  }
  if (asked === null) return
  box.append(place(el('div', { className: 'asked' }), Math.min(1, Math.max(0, at(asked)))))
  if (asked < from || asked > to) box.append(el('div', { className: asked < from ? 'far left' : 'far right', textContent: asked < from ? `\u2190 ${cash(asked)}` : `${cash(asked)} \u2192` }))
}

const WHY = ['start', 'model', 'engine', 'year', 'miles', 'accident', 'gearbox', 'end']      // a fixed order: rows must not jump while a slider moves
function showWhy() {
  const { start, price, parts } = model.explain(asCar(car)), first = hundreds(start), last = hundreds(price)
  const dollars = Object.fromEntries(parts.map(p => [p.name, hundreds(p.dollars)])), biggest = Object.keys(dollars).reduce((a, b) => Math.abs(dollars[b]) > Math.abs(dollars[a]) ? b : a)
  dollars[biggest] += last - first - Object.values(dollars).reduce((a, b) => a + b, 0)      // rounding must not break the sum
  const detail = { start: t.startIs, model: `${car.brand} ${car.model}`, year: car.year, miles: t.mileage(car.miles), engine: engineName(car.engine), gearbox: car.manual ? t.manual : t.automatic, accident: t.accidentIs(car.accident) }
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
  $('similar-sub').textContent = t.similarSub(total, testing !== null)
  $('similar').replaceChildren(...similar.map(i => {
    const b = el('button', { type: 'button' }, el('b', { textContent: `${data.year[i]} ${data.trims[data.trim[i]]}` }), el('b', { className: 'cost', textContent: cash(data.price[i]) }),
      el('span', { textContent: [t.mileage(data.miles[i]), engineName(data.engine[i], t.someEngine), data.accident[i] ? t.hadAccident : ''].filter(Boolean).join(' · ') }))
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

const ruler = document.createElement('canvas').getContext('2d')
function showChart({ rows, from, to }) {
  const oldest = Math.max(from, car.year - 4), newest = Math.min(to, car.year + 4), other = [...new Set([oldest, newest])].filter(y => y !== car.year)
  const listings = rows.filter(i => data.year[i] >= oldest && data.year[i] <= newest), maxMiles = milesAxis([car.miles, ...listings.map(i => data.miles[i])]), points = 61, stop = i => i * maxMiles / (points - 1)
  const curve = year => {                 // moving along the mileage does not change the curves, so they are kept
    const key = JSON.stringify([car.brand, car.model, year, car.engine, car.manual, car.accident, maxMiles])
    if (!curves.has(key)) { if (curves.size > 60) curves.clear(); curves.set(key, Array.from({ length: points }, (_, i) => model.predict(asCar({ ...car, year, miles: stop(i) })))) }
    return curves.get(key)
  }
  const mine = curve(car.year), others = other.map(year => ({ year, line: curve(year) }))
  const { gap, end: maxPrice } = priceAxis(Math.max(...mine.map(p => p.high), ...others.map(o => o.line[0].price)), listings.map(i => data.price[i]))
  const box = $('chart'), W = box.clientWidth, H = box.clientHeight, right = 48, bottom = 28, top = 12, prices = Array.from({ length: Math.round(maxPrice / gap) + 1 }, (_, i) => i * gap)
  ruler.font = `13px ${getComputedStyle(box).fontFamily}`
  const left = Math.ceil(Math.max(...prices.map(v => ruler.measureText(short(v)).width))) + 12, tick = [50000, 100000].find(k => maxMiles % k === 0 && (W - left - right) * k / maxMiles > 110) ?? maxMiles / 2       // room for the last label, which is the longest
  const x = m => left + m / maxMiles * (W - left - right), y = p => H - bottom - Math.min(1, p / maxPrice) * (H - bottom - top)
  const dots = (line, key) => line.map((p, i) => `${x(stop(i)).toFixed(1)} ${y(p[key]).toFixed(1)}`)
  const path = line => `M${dots(line, 'price').join('L')}`
  const parts = []
  for (const v of prices) parts.push(svg('line', { class: 'grid', x1: left, x2: W - right, y1: y(v), y2: y(v) }), svg('text', { x: 0, y: y(v) + 4 }, short(v)))
  for (let m = 0; m <= maxMiles; m += tick) parts.push(svg('text', { x: m === maxMiles ? W : x(m), y: H - 6, 'text-anchor': m ? m === maxMiles ? 'end' : 'middle' : 'start' }, m === maxMiles ? t.mileage(m) : num(m)))
  parts.push(svg('path', { class: 'area', d: `M${[...dots(mine, 'high'), ...dots(mine, 'low').reverse()].join('L')}Z` }))
  const over = listings.filter(i => data.price[i] > maxPrice)
  for (const i of listings) parts.push(over.includes(i) ? svg('path', { class: 'listing', d: `M${x(data.miles[i])} ${top - 12}l8 13h-16z`, 'data-listing': i }) : svg('circle', { class: 'listing', cx: x(data.miles[i]), cy: y(data.price[i]), r: 4.5, 'data-listing': i }))
  for (const o of others) parts.push(svg('path', { class: 'other', d: path(o.line) }))
  parts.push(svg('path', { class: 'this', d: path(mine) }))
  // Year names at the right end, pushed apart when the lines end close together
  const names = [...others.map(o => ({ year: o.year, y: y(o.line.at(-1).price) })), { year: car.year, y: y(mine.at(-1).price), mine: true }].sort((a, b) => a.y - b.y)
  for (let i = 1; i < names.length; i++) names[i].y = Math.max(names[i].y, names[i - 1].y + 17)
  const spill = names.at(-1).y - (H - bottom - 2)
  if (spill > 0) for (let i = names.length - 1, limit = H - bottom - 2; i >= 0; i--, limit -= 17) names[i].y = Math.min(names[i].y, limit)
  for (const n of names) parts.push(svg('text', { class: n.mine ? 'year this' : 'year', x: W - right + 8, y: n.y + 5 }, n.year))
  const now = model.predict(asCar(car))
  parts.push(svg('circle', { class: 'now', cx: x(car.miles), cy: y(now.price), r: 9 }))
  $('chart-now').replaceChildren(el('b', { textContent: usd(now.price) }), ` ${usd(now.low)} ${t.to} ${usd(now.high)} `, el('strong', { textContent: t.doubt }))
  const label = t.chartLabel(`${car.year} ${car.brand} ${car.model}`, usd(mine[0].price), usd(mine.at(-1).price), t.mileage(maxMiles))
  $('chart-sub').textContent = t.chartSub(car.year, oldest, newest) + (over.length ? t.chartOver(over.length, cash(over.length === 1 ? data.price[over[0]] : maxPrice)) : '')
  box.replaceChildren(svg('svg', { role: 'img', 'aria-label': label }, ...parts), el('div', { className: 'tip' }))
  chart = { x, y, left, right, W, H, bottom, top, maxMiles }
}
const short = v => v === 0 ? cash(0) : lang === 'uk' ? (v >= 1e6 ? `${num(v / 1e6)}\u00a0млн\u00a0$` : `${num(v / 1000)}\u00a0тис.\u00a0$`) : v >= 1e6 ? `$${v / 1e6}M` : `$${v / 1000}k`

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
  const { score } = data, pct = v => `${lang === 'uk' ? String(v).replace('.', ',') : v}%`, names = t.tiers(...score.limits)
  $('trust-sub').textContent = t.trustSub(score)
  const line = (name, s) => el('tr', {}, el('th', { scope: 'row', textContent: name }), el('td', { textContent: num(s.cars) }), el('td', { textContent: pct(s.median) }), el('td', { textContent: pct(s.inside) }))
  $('trust').replaceChildren(el('thead', {}, el('tr', {}, ...t.trustHead.map(h => el('th', { scope: 'col', textContent: h })))), el('tbody', {}, ...score.tiers.map((s, i) => line(names[i], s)), line(t.all, score)))
}

const WARNING = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3 1.5 21h21zM12 10v5M12 17.5v.5"/></svg>'
let later
function update() {
  const known = settle(), answer = model.predict(asCar(car)), others = known.rows.filter(i => i !== testing), similar = closest(data, others, car), name = `${car.year} ${car.brand} ${car.model}`
  showForm(known)
  $('car').replaceChildren(name, el('small', { textContent: testing === null ? `${t.mileage(car.miles)} · ${engineName(car.engine, t.someEngine)}` : `${data.trims[data.trim[testing]]} · ${t.mileage(car.miles)}` }))
  showPrice(answer.price)
  showScale(answer, similar)
  const asked = testing === null ? null : data.price[testing], inside = asked >= answer.low && asked <= answer.high
  const view = judge(data, others, similar, car.year, answer), apart = view.says === 'all', doubt = apart && !inside        // a seller whose price is inside the range speaks for it
  const dots = $('scale').querySelectorAll('.dot').length, grey = dots ? t.dots(similar.length - dots, view.mixed && view.says !== 'usual') : '', found = apart ? `<b>${t.doubt}.</b> ${t.apart(view, asked !== null)}` : view.says === 'closest' ? t.closest(view.above) : view.says === 'few' ? t.few(view.count, car.year, asked !== null) : t.range
  $('note').innerHTML = doubt ? `${WARNING}<span>${found}${grey && `<small>${grey}</small>`}</span>` : `${apart ? t.apart(view, asked !== null) : found} ${grey}`
  for (const id of ['answer', 'chart-now', 'dock']) $(id).classList.toggle('doubt', doubt)
  $('dock-car').textContent = name
  $('dock-range').textContent = doubt ? t.doubt : `${usd(answer.low)} ${t.to} ${usd(answer.high)}`
  $('checked').hidden = testing === null
  if (testing !== null) {
    const off = Math.round((answer.price / asked - 1) * 100)
    $('checked').innerHTML = t.checked(cash(asked), off ? (off > 0 ? t.over(off) : t.under(-off)) : t.same, inside)
  }
  showWhy()
  showChart(known)
  showSimilar(similar, others.length)
  clearTimeout(later)
  later = setTimeout(() => {                 // not on every step of a slider
    $('spoken').textContent = `${t.spoken(name, usd(answer.price), usd(answer.low), usd(answer.high))}.${doubt ? ` ${t.doubt}.` : ''}`
    const link = toLink(car, testing)
    if (link !== location.hash) history.replaceState(null, '', link === home ? location.pathname + location.search : link)
  }, 400)
}

const change = part => { testing = null; Object.assign(car, part); update() }

function listen() {
  $('brand').onchange = e => change({ brand: e.target.value })
  $('model').onchange = e => change({ model: e.target.value })
  $('engine').onchange = e => change({ engine: +e.target.value })
  $('year-range').oninput = e => change({ year: +e.target.value })
  $('miles-range').oninput = e => change({ miles: +e.target.value })
  typed('year', () => [+$('year-range').min, +$('year-range').max])
  typed('miles', () => [0, MOST_MILES])
  for (const name of ['manual', 'accident']) document.querySelectorAll(`[name=${name}]`).forEach(i => { i.onchange = () => change({ [name]: +i.value }) })
  $('form').onsubmit = e => e.preventDefault()
  $('test').onclick = () => {
    const rest = data.rows.filter(i => data.unseen[i] && i !== testing)
    testing = rest[Math.floor(Math.random() * rest.length)]
    car = listing(testing)
    update()
    const { top, bottom } = $('checked').getBoundingClientRect()
    if (top < 0 || bottom > innerHeight) $('car').scrollIntoView({ block: 'start' })
  }
  $('dock').onclick = () => $('car').scrollIntoView({ block: 'start' })
  $('chart').onpointermove = hover
  $('chart').onpointerleave = leave
  $('chart').onclick = e => change({ miles: milesAt(e) })
  addEventListener('hashchange', () => { take(location.hash); update() })
  new ResizeObserver(() => { if (chart && chart.W !== $('chart').clientWidth) showChart(settle()) }).observe($('chart'))
  new IntersectionObserver(([e]) => $('dock').classList.toggle('away', e.isIntersecting || e.boundingClientRect.top < 0)).observe($('price'))
}

/** Takes the car from the address. An address without one means the Ford F-150 that the page starts with. */
function take(hash) {
  const link = fromLink(data, hash)
  testing = link?.test ?? null
  car = testing !== null ? listing(testing) : link?.car ?? { brand: 'Ford', model: 'F-150', year: 2019, miles: 45000, engine: -1, manual: 0, accident: 0 }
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
    take('')
    settle()
    home = toLink(car, null)
    take(location.hash)
    document.querySelectorAll('#form :disabled, #dock').forEach(e => { e.disabled = false })
    listen()
    update()
    showTrust()
  } catch (error) {
    console.error(error)
    document.body.classList.add('broken')
    $('failed').hidden = false
  }
  $('result').removeAttribute('aria-busy')
}

document.querySelectorAll('[data-lang]').forEach(b => { b.onclick = () => speakLanguage(b.dataset.lang) })
$('again').onclick = () => location.reload()
let saved
try { saved = localStorage.getItem('car-price-language') } catch { /* private mode */ }
speakLanguage(saved === 'uk' ? 'uk' : 'en')
start()

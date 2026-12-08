// Renders the plot specs emitted by lab.py as SVG strings.
// Tokyo Metro line colours: Tozai, Chiyoda, Marunouchi, Fukutoshin, Namboku, Yurakucho, Hibiya, Ginza (course line last)
const COLORS = ['#009bbf', '#00a051', '#e60012', '#9c5e31', '#00ada9', '#c1a470', '#9caeb7', '#f39700']
const W = 560, H = 300, L = 72, R = 28, T = 28, B = 34
const esc = (s: string) => s.replace(/[&<>]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' })[c]!)
const fmt = (v: number) => (Math.abs(v) >= 1e4 || (v !== 0 && Math.abs(v) < 1e-2) ? v.toExponential(1) : +v.toPrecision(3) + '')

function frame(title: string, body: string, h = H) {
  return `<svg viewBox="0 0 ${W} ${h}" class="plot" role="img" aria-label="${esc(title || 'plot')}">` +
    `<text x="${L}" y="17" class="pt">${esc(title)}</text>${body}</svg>`
}

function xy(spec: any, pts: { x: number[]; y: number[] }[], draw: (sx: (v: number) => number, sy: (v: number) => number) => string) {
  const tx = (v: number) => (spec.logx ? Math.log10(v) : v)
  const ty = (v: number) => (spec.logy ? Math.log10(v) : v)
  const xs = pts.flatMap(p => p.x).map(tx).filter(Number.isFinite)
  const ys = pts.flatMap(p => p.y).filter(v => v != null).map(ty).filter(Number.isFinite)
  if (!xs.length || !ys.length) return frame(spec.title, `<text x="${W / 2}" y="${H / 2}" text-anchor="middle" class="pa">nothing finite to plot (all NaN/inf?)</text>`)
  let [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)]
  if (x0 === x1) { x0 -= 1; x1 += 1 }
  if (y0 === y1) { y0 -= 1; y1 += 1 }
  const pad = (y1 - y0) * 0.05; y0 -= pad; y1 += pad
  const sx = (v: number) => L + ((tx(v) - x0) / (x1 - x0)) * (W - L - R)
  const sy = (v: number) => H - B - ((ty(v) - y0) / (y1 - y0)) * (H - T - B)
  let g = ''
  for (let i = 0; i <= 4; i++) {
    const yv = y0 + ((y1 - y0) * i) / 4, py = H - B - ((H - T - B) * i) / 4
    const xv = x0 + ((x1 - x0) * i) / 4, px = L + ((W - L - R) * i) / 4
    g += `<line x1="${L}" x2="${W - R}" y1="${py}" y2="${py}" class="pg"/>` +
      `<text x="${L - 8}" y="${py + 4}" text-anchor="end" class="pa">${fmt(spec.logy ? 10 ** yv : yv)}</text>` +
      `<text x="${px}" y="${H - B + 16}" text-anchor="middle" class="pa">${fmt(spec.logx ? 10 ** xv : xv)}</text>`
  }
  g += `<text x="${(L + W - R) / 2}" y="${H - 3}" text-anchor="middle" class="pa">${esc(spec.xlabel || '')}</text>`
  if (spec.ylabel) g += `<text transform="translate(12 ${(T + H - B) / 2}) rotate(-90)" text-anchor="middle" class="pa">${esc(spec.ylabel)}</text>`
  return frame(spec.title, g + draw(sx, sy))
}

export function renderPlot(spec: any): string {
  if (spec.kind === 'line') {
    return xy(spec, spec.series, (sx, sy) => spec.series.map((s: any, i: number) => {
      let d = '', pen = false
      s.y.forEach((y: number | null, j: number) => {
        const px = sx(s.x[j]), py = y == null ? NaN : sy(y)
        if (Number.isFinite(px) && Number.isFinite(py)) { d += `${pen ? 'L' : 'M'}${px.toFixed(1)} ${py.toFixed(1)}`; pen = true } else pen = false
      })
      const label = spec.labels?.[i]
      return `<path d="${d}" fill="none" stroke="${COLORS[i % 8]}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"/>` +
        (label ? `<text x="${W - R - 4}" y="${T + 14 + i * 15}" text-anchor="end" class="pa" style="fill:${COLORS[i % 8]}">${esc(label)}</text>` : '')
    }).join(''))
  }
  if (spec.kind === 'scatter') {
    return xy(spec, [{ x: spec.x, y: spec.y }], (sx, sy) => spec.x.map((x: number, i: number) =>
      `<circle cx="${sx(x).toFixed(1)}" cy="${sy(spec.y[i]).toFixed(1)}" r="2.75" fill="${COLORS[(spec.c?.[i] ?? 0) % 8]}" fill-opacity=".85"/>`).join(''))
  }
  // heatmap
  const z: (number | null)[][] = spec.z
  const rows = z.length, cols = z[0]?.length ?? 0
  const flat = z.flat().filter((v): v is number => v != null)
  const lo = Math.min(...flat), hi = Math.max(...flat)
  const cell = Math.min((W - L - R) / cols, 26), top = T + (spec.xticks ? 14 : 0)
  const h = top + cell * rows + 8
  let g = ''
  z.forEach((row, r) => row.forEach((v, c) => {
    const a = v == null ? 0 : hi === lo ? 0.5 : (v - lo) / (hi - lo)
    g += `<rect x="${L + c * cell}" y="${top + r * cell}" width="${cell}" height="${cell}" fill="${v == null ? '#e60012' : '#009bbf'}" fill-opacity="${v == null ? 1 : a.toFixed(3)}"><title>[${r}, ${c}] = ${v == null ? 'nan' : fmt(v)}</title></rect>`
  }))
  spec.xticks?.forEach((t: string, c: number) => { g += `<text x="${L + (c + 0.5) * cell}" y="${top - 4}" text-anchor="middle" class="pa">${esc(t)}</text>` })
  spec.yticks?.forEach((t: string, r: number) => { g += `<text x="${L - 6}" y="${top + (r + 0.5) * cell + 4}" text-anchor="end" class="pa">${esc(t)}</text>` })
  g += `<rect x="${L}" y="${top}" width="${cell * cols}" height="${cell * rows}" fill="none" class="pg"/>`
  return frame(`${spec.title}${spec.title ? ' · ' : ''}min ${fmt(lo)}, max ${fmt(hi)} (hover a cell)`, g, h)
}

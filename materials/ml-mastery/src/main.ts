import { marked } from 'marked'
import { EditorView, basicSetup } from 'codemirror'
import { keymap } from '@codemirror/view'
import { Prec } from '@codemirror/state'
import { indentWithTab } from '@codemirror/commands'
import { indentUnit, HighlightStyle, syntaxHighlighting } from '@codemirror/language'
import { tags as t } from '@lezer/highlight'
import { python } from '@codemirror/lang-python'
import { parseLesson, type Block, type Lesson } from './parse.ts'
import { renderPlot } from './plots.ts'
import { run, stop, busy } from './runner.ts'
import './style.css'

const files = import.meta.glob('./lessons/*.md', { query: '?raw', import: 'default', eager: true }) as Record<string, string>
const lessons: Lesson[] = Object.keys(files).sort().map(p => parseLesson(p.split('/').pop()!.replace('.md', ''), files[p]))

// ---- progress (localStorage) ----------------------------------------
interface Saved { code?: string; done?: boolean; choice?: number; fails?: number; text?: string; hints?: number }
const KEY = 'ml-mastery:v1'
let store: Record<string, Saved> = {}
try { store = JSON.parse(localStorage.getItem(KEY) ?? '{}') } catch { /* corrupted or blocked: start fresh */ }
const saved = (k: string) => (store[k] ??= {})
const persist = () => { try { localStorage.setItem(KEY, JSON.stringify(store)) } catch { /* private mode */ } }

const graded = (b: Block) => b.t === 'predict' || b.t === 'reflect' || (b.t === 'code' && !!b.tests)
const progress = (l: Lesson) => {
  const g = l.blocks.filter(graded) as Extract<Block, { id: string }>[]
  return [g.filter(b => store[`${l.id}/${b.id}`]?.done).length, g.length]
}

// ---- tiny DOM helper --------------------------------------------------
function el<K extends keyof HTMLElementTagNameMap>(tag: K, cls = '', html = ''): HTMLElementTagNameMap[K] {
  const e = document.createElement(tag)
  if (cls) e.className = cls
  if (html) e.innerHTML = html
  return e
}

// Two-step inline confirmation for destructive actions (avoids blocking window.confirm)
function armConfirm(btn: HTMLButtonElement, idleHtml: string, confirmHtml: string, onConfirm: () => void) {
  let armed = false
  let timer = 0
  const setLabel = (html: string, confirming: boolean) => {
    btn.classList.add('transitioning')
    btn.classList.toggle('confirming', confirming)
    setTimeout(() => {
      btn.innerHTML = html
      btn.classList.remove('transitioning')
    }, 90)
  }
  btn.onclick = () => {
    if (!armed) {
      armed = true
      setLabel(confirmHtml, true)
      timer = window.setTimeout(() => {
        armed = false
        setLabel(idleHtml, false)
      }, 2600)
    } else {
      clearTimeout(timer)
      armed = false
      setLabel(idleHtml, false)
      onConfirm()
    }
  }
}

// editor colours come from the page tokens, so light/dark follow the site
const edTheme = EditorView.theme({
  '&': { background: 'var(--code)', color: 'var(--ink)' },
  '.cm-gutters': { background: 'var(--code)', color: 'var(--mute)', border: 'none' },
  '.cm-activeLine, .cm-activeLineGutter': { background: 'color-mix(in srgb, var(--ink) 5%, transparent)' },
  '.cm-cursor': { borderLeftColor: 'var(--metal)' },
  '&.cm-focused .cm-selectionBackground, .cm-selectionBackground': { background: 'var(--sel) !important' },
  '&.cm-focused': { outline: 'none' },
})
const edHighlight = syntaxHighlighting(HighlightStyle.define([
  { tag: [t.keyword, t.controlKeyword, t.definitionKeyword, t.operatorKeyword], color: 'var(--kw)' },
  { tag: [t.string, t.special(t.string)], color: 'var(--str)' },
  { tag: [t.number, t.bool, t.null], color: 'var(--num)' },
  { tag: [t.comment], color: 'var(--mute)', fontStyle: 'italic' },
  { tag: [t.function(t.variableName), t.function(t.propertyName), t.definition(t.function(t.variableName))], color: 'var(--fn)' },
  { tag: [t.className, t.definition(t.className)], color: 'var(--fn)', fontWeight: '600' },
]))
const md = (s: string) => marked.parse(s, { async: false }) as string
const code = (i: number) => String(i).padStart(2, '0')
const svg = (d: string, cls = '') => `<svg class="${cls}" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${d}"/></svg>`
const ICON = {
  check: 'M4.5 10.5l3.5 3.5 7.5-8',
  next: 'M4 10h12M11 5l5 5-5 5',
  prev: 'M16 10H4M9 5l-5 5 5 5',
  play: 'M7.5 5.2l7 4.8-7 4.8z',
}

const app = document.getElementById('app')!
const nav = el('nav', 'side')
const main = el('main')
main.id = 'main'
main.tabIndex = -1
app.append(nav, main)

let navMounted = false
let lineWatch: ResizeObserver | null = null
// The line is solid up to the station you are standing at and faint beyond it.
function markRoute() {
  const line = nav.querySelector<HTMLElement>('.line')
  const active = line?.querySelector<HTMLElement>('.st.on a')
  if (!line || !active) return
  const lineBox = line.getBoundingClientRect()
  const aBox = active.getBoundingClientRect()
  line.style.setProperty('--at-y', `${aBox.top - lineBox.top + aBox.height / 2}px`)
}
function renderNav(activeId: string, scrollActive = false) {
  const [d, total] = lessons.map(progress).reduce((a, b) => [a[0] + b[0], a[1] + b[1]], [0, 0])
  const pct = total ? Math.round((d / total) * 100) : 0
  if (!navMounted) {
    nav.setAttribute('aria-label', 'Course stations')
    nav.innerHTML = `<div class="side-top">
        <a class="brand" href="#/"><span class="mark" aria-hidden="true">M</span><span class="brand-txt"><b>ML</b><span>From the metal</span></span></a>
        <div class="total"><span class="total-txt"><b class="total-d">${d}</b><span class="total-of">/ ${total}</span><span class="total-lbl">stops cleared</span></span><span class="meter" aria-hidden="true"><span class="meter-fill" style="--pct:${pct}%"></span></span></div>
      </div>
      <ol class="line">${lessons.map((l, i) => {
        const [a, b] = progress(l)
        return `<li class="st" data-id="${l.id}"><a href="#/${l.id}"><span class="dot" aria-hidden="true"></span><span class="sc">M ${code(i)}</span><span class="tt">${l.title}</span><span class="pr">${b ? `${a}/${b}` : ''}</span></a></li>`
      }).join('')}</ol>
      <button class="reset" type="button" title="Erase all saved code and progress">Reset progress</button>`
    armConfirm(nav.querySelector<HTMLButtonElement>('.reset')!, 'Reset progress', 'Confirm reset?', () => {
      store = {}; persist(); route()
    })
    navMounted = true
  } else {
    nav.querySelector('.total-d')!.textContent = String(d)
    nav.querySelector<HTMLElement>('.meter-fill')!.style.setProperty('--pct', `${pct}%`)
  }
  lessons.forEach(l => {
    const [a, b] = progress(l)
    const on = l.id === activeId
    const li = nav.querySelector<HTMLLIElement>(`.st[data-id="${l.id}"]`)!
    li.classList.toggle('on', on)
    li.classList.toggle('full', b > 0 && a === b)
    li.classList.toggle('part', a > 0 && a < b)
    const link = li.querySelector('a')!
    if (on) link.setAttribute('aria-current', 'page')
    else link.removeAttribute('aria-current')
    li.querySelector('.pr')!.innerHTML = b ? `${a}/${b}<span class="sr"> cleared</span>` : ''
  })

  if (scrollActive) {
    nav.querySelector('.line .on')?.scrollIntoView({ block: 'nearest', inline: 'center' })
  }
  markRoute()
  if (!lineWatch) {
    lineWatch = new ResizeObserver(markRoute)
    lineWatch.observe(nav.querySelector('.line')!)
    document.fonts?.ready.then(markRoute)
  }
}

// ---- blocks -----------------------------------------------------------
function predictBlock(l: Lesson, b: Extract<Block, { t: 'predict' }>) {
  const s = saved(`${l.id}/${b.id}`)
  const box = el('section', `stop predict ${s.done ? 'done' : ''}`)
  box.innerHTML = `<span class="stop-dot" aria-hidden="true"></span>
    <div class="tag"><span class="kind">Predict</span><span class="badge">${svg(ICON.check)}Cleared</span></div>
    <div class="q">${md(b.q)}</div>`
  const opts = el('div', 'opts')
  const foot = el('div', 'stop-foot')
  const buttons = b.options.map((o, i) => {
    const btn = el('button', 'opt', marked.parseInline(o, { async: false }) as string)
    btn.type = 'button'
    btn.onclick = () => {
      if (s.choice != null) return
      s.choice = i; s.done = true; persist()
      syncState()
      renderNav(l.id)
    }
    opts.append(btn)
    return btn
  })
  box.append(opts, foot)

  function syncState() {
    box.classList.toggle('done', !!s.done)
    if (s.choice != null) {
      buttons.forEach((btn, i) => {
        btn.disabled = true
        btn.classList.toggle('right', i === b.answer)
        btn.classList.toggle('wrong', i === s.choice && i !== b.answer)
        btn.setAttribute('aria-label', `${btn.textContent}${i === b.answer ? ' — correct answer' : i === s.choice ? ' — your answer, incorrect' : ''}`)
      })
      foot.innerHTML = ''
      foot.append(el('div', `why ${s.choice === b.answer ? 'ok' : 'no'}`, `<b>${s.choice === b.answer ? 'Correct.' : 'Not quite.'}</b> ${md(b.why)}`))
    } else {
      foot.innerHTML = `<small class="note">Commit to an answer before reading on. Being wrong here is how the intuition gets built.</small>`
    }
  }
  syncState()
  return box
}

function reflectBlock(l: Lesson, b: Extract<Block, { t: 'reflect' }>) {
  const s = saved(`${l.id}/${b.id}`)
  const box = el('section', `stop reflect ${s.done ? 'done' : ''}`)
  box.innerHTML = `<span class="stop-dot" aria-hidden="true"></span>
    <div class="tag"><span class="kind">Explain it</span><span class="badge">${svg(ICON.check)}Cleared</span></div>
    <div class="q">${md(b.q)}</div>`
  const ta = el('textarea')
  ta.setAttribute('aria-label', 'Your explanation')
  ta.placeholder = 'Write your explanation in your own words (a few sentences). The reference answer unlocks once you have written something.'
  ta.value = s.text ?? ''
  const bar = el('div', 'bar')
  const btn = el('button', 'btn', 'Compare with reference answer')
  btn.type = 'button'
  const count = el('span', 'char-note')
  bar.append(btn, count)
  const ans = el('div', 'why')
  ans.hidden = !s.done

  const sync = () => {
    const len = ta.value.trim().length
    btn.disabled = len < 40 && !s.done
    const rem = Math.max(0, 40 - len)
    count.textContent = rem > 0 ? `${rem} more character${rem === 1 ? '' : 's'} to unlock` : 'Ready to compare'
    count.classList.toggle('ready', rem === 0)
  }
  ta.oninput = () => { s.text = ta.value; persist(); sync() }
  const show = () => {
    ans.hidden = false
    ans.innerHTML = `<b>Reference answer.</b> ${md(b.answer)}`
    bar.remove()
  }
  btn.onclick = () => { s.done = true; persist(); show(); box.classList.add('done'); renderNav(l.id) }
  box.append(ta, bar, ans)
  sync()
  if (s.done) show()
  return box
}

function codeBlock(l: Lesson, b: Extract<Block, { t: 'code' }>) {
  const s = saved(`${l.id}/${b.id}`)
  const isEx = !!b.tests
  const box = el('section', `stop card code ${isEx ? 'exercise' : 'experiment'} ${s.done ? 'done' : ''}`)
  box.innerHTML = `<span class="stop-dot" aria-hidden="true"></span>
    <div class="tag"><span class="kind">${isEx ? 'Exercise' : 'Experiment'}</span><h2 class="title">${b.title}</h2>${isEx ? `<span class="badge">${svg(ICON.check)}Cleared</span>` : ''}</div>` +
    (b.prompt ? `<div class="prompt">${md(b.prompt)}</div>` : '')
  const edWrap = el('div', 'editor')
  const bar = el('div', 'bar')
  const out = el('pre', 'out')
  const plots = el('div', 'plots')
  const verdict = el('div', 'verdict')
  verdict.setAttribute('aria-live', 'polite')
  const hintsBox = el('div', 'hints')
  const extraBar = el('div', 'bar extra-bar')
  const solBox = el('div', 'sol-wrap')
  const debriefBox = el('div', 'debrief-wrap')
  box.append(edWrap, bar, verdict, out, plots, hintsBox, extraBar, solBox, debriefBox)

  const kbdText = `${/Mac/.test(navigator.platform) ? '⌘' : 'Ctrl'}↵`
  const idleRunHtml = `<span class="btn-content">${svg(ICON.play, 'ico-play')}<span>${isEx ? 'Run &amp; check' : 'Run'}</span><kbd aria-hidden="true">${kbdText}</kbd></span>`
  const runBtn = el('button', 'btn primary', idleRunHtml)
  runBtn.type = 'button'
  runBtn.title = 'Ctrl/Cmd + Enter'
  const stopBtn = el('button', 'btn', 'Stop'); stopBtn.type = 'button'; stopBtn.hidden = true
  const resetBtn = el('button', 'btn ghost', 'Reset code'); resetBtn.type = 'button'
  bar.append(runBtn, stopBtn, resetBtn)

  const view = new EditorView({
    doc: s.code ?? b.starter,
    parent: edWrap,
    extensions: [
      Prec.highest(keymap.of([{ key: 'Mod-Enter', run: () => { go(); return true } }])),
      basicSetup, keymap.of([indentWithTab]), indentUnit.of('    '), python(), edTheme, edHighlight,
      EditorView.updateListener.of(u => { if (u.docChanged) { s.code = u.state.doc.toString(); persist() } }),
    ],
  })
  armConfirm(resetBtn, 'Reset code', 'Confirm reset?', () => {
    view.dispatch({ changes: { from: 0, to: view.state.doc.length, insert: b.starter } })
  })

  async function go() {
    if (busy()) return
    out.textContent = ''; plots.innerHTML = ''; verdict.className = 'verdict running'; verdict.textContent = 'Running…'
    runBtn.disabled = true; stopBtn.hidden = false
    const t0 = performance.now()
    const r = await run({ setup: b.setup, code: view.state.doc.toString(), tests: b.tests }, {
      out: t => { out.textContent += t; out.scrollTop = out.scrollHeight },
      plot: spec => plots.insertAdjacentHTML('beforeend', renderPlot(spec)),
      loading: on => { verdict.textContent = on ? 'Loading Python (first run only, a few seconds)…' : 'Running…' },
    })
    runBtn.disabled = false; stopBtn.hidden = true
    const secs = ((performance.now() - t0) / 1000).toFixed(1)
    verdict.className = `verdict ${r.status}`
    if (r.status === 'pass') {
      verdict.textContent = `All checks passed (${secs}s).`
      s.done = true; box.classList.add('done')
    } else if (r.status === 'ok') verdict.textContent = `Finished in ${secs}s.`
    else if (r.status === 'stopped') verdict.textContent = 'Stopped. The interpreter restarts on the next run.'
    else {
      verdict.textContent = (r.status === 'fail' ? 'Check failed: ' : '') + r.msg
      if (isEx) s.fails = (s.fails ?? 0) + 1
    }
    persist(); syncExtra(); renderNav(l.id)
  }
  runBtn.onclick = go
  stopBtn.onclick = stop

  // hints, gated solution, debrief (incremental DOM updates so existing hints don't re-animate)
  const NEED = 3
  let renderedHints = 0
  let solShown = false
  let debriefRendered = false

  function syncExtra() {
    const shown = s.hints ?? 0
    while (renderedHints < shown && renderedHints < b.hints.length) {
      const idx = renderedHints
      hintsBox.append(el('div', 'hint', `<b>Hint ${idx + 1}.</b> ${md(b.hints[idx])}`))
      renderedHints++
    }
    extraBar.innerHTML = ''
    if (shown < b.hints.length) {
      const hb = el('button', 'btn ghost', `Show hint ${shown + 1} of ${b.hints.length}`)
      hb.type = 'button'
      hb.onclick = () => { s.hints = shown + 1; persist(); syncExtra() }
      extraBar.append(hb)
    }
    if (b.solution && isEx && !solShown) {
      const unlocked = s.done || (s.fails ?? 0) >= NEED
      const sb = el('button', 'btn ghost', unlocked ? 'Show reference solution' : `Solution unlocks after ${NEED} failed attempts (${s.fails ?? 0}/${NEED})`)
      sb.type = 'button'
      sb.disabled = !unlocked
      sb.onclick = () => {
        solShown = true
        const pre = el('pre', 'solution'); pre.textContent = b.solution
        solBox.append(pre)
        syncExtra()
      }
      extraBar.append(sb)
    }
    extraBar.hidden = extraBar.childElementCount === 0
    if (s.done && b.debrief && !debriefRendered) {
      debriefRendered = true
      debriefBox.append(el('div', 'debrief', `<b>Debrief.</b> ${md(b.debrief)}`))
    }
  }
  syncExtra()
  return box
}

// ---- routing ----------------------------------------------------------
let pagerWatch: ResizeObserver | null = null
function route() {
  if (busy()) stop()
  pagerWatch?.disconnect()
  const id = location.hash.replace(/^#\//, '')
  const i = Math.max(0, lessons.findIndex(l => l.id === id))
  const l = lessons[i]
  renderNav(l.id, true)
  document.title = `${l.title} · ML from the Metal`
  main.innerHTML = ''
  const art = el('article')
  const [, stops] = progress(l)
  art.append(el('header', 'head', `<div class="station" aria-label="Station M ${code(i)}"><span>M</span><b>${code(i)}</b></div><div class="head-txt"><p class="kicker"><span>Chapter ${code(i)}</span><span class="kicker-dot" aria-hidden="true">·</span><span>${stops} stop${stops === 1 ? '' : 's'}</span></p><h1>${l.title}</h1><p class="lede">${l.tagline}</p></div>`))
  const track = el('div', 'route')
  for (const b of l.blocks) {
    if (b.t === 'md') track.append(el('div', 'prose', md(b.src)))
    else if (b.t === 'predict') track.append(predictBlock(l, b))
    else if (b.t === 'reflect') track.append(reflectBlock(l, b))
    else track.append(codeBlock(l, b))
  }
  const foot = el('footer', 'pager')
  foot.append(el('span', 'term-dot', ''))
  if (lessons[i - 1]) {
    const prev = el('a', 'prev', `${svg(ICON.prev, 'arr-prev')}<span>M ${code(i - 1)} ${lessons[i - 1].title}</span>`)
    prev.href = `#/${lessons[i - 1].id}`
    foot.append(prev)
  } else {
    foot.append(el('span', 'prev-spacer'))
  }
  if (lessons[i + 1]) {
    const [, nextStops] = progress(lessons[i + 1])
    const next = el('a', 'next', `<span class="chip"><span>M</span><b>${code(i + 1)}</b></span><span class="lbl">Next station · ${nextStops} stops</span><span class="nm">${lessons[i + 1].title}</span>${svg(ICON.next, 'arr')}`)
    next.href = `#/${lessons[i + 1].id}`
    foot.append(next)
  } else {
    foot.append(el('span', 'end-line', 'End of the line'))
  }
  track.append(foot)
  // end the route exactly at the terminus dot in the middle of the pager
  const setLineEnd = () => track.style.setProperty('--line-end', `${foot.offsetHeight / 2}px`)
  setLineEnd()
  pagerWatch = new ResizeObserver(setLineEnd)
  pagerWatch.observe(foot)
  art.append(track)
  main.append(art)
  main.scrollTop = 0; window.scrollTo(0, 0)
}
addEventListener('hashchange', route)
route()

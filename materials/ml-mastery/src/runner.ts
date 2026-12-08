// One Python worker, one run at a time.
export interface Result { status: 'ok' | 'pass' | 'fail' | 'error' | 'stopped'; msg: string }
interface Handlers { out: (text: string) => void; plot: (spec: any) => void; loading: (on: boolean) => void }

let worker: Worker | null = null
let isReady = false
let finish: ((r: Result) => void) | null = null
let current: Handlers | null = null

function boot() {
  isReady = false
  worker = new Worker(new URL('./pyworker.ts', import.meta.url), { type: 'module' })
  worker.onmessage = e => {
    const m = e.data
    if (typeof m === 'string') current?.plot(JSON.parse(m)) // lab.py posts plots as JSON strings
    else if (m.type === 'ready') { isReady = true; current?.loading(false) }
    else if (m.type === 'out') current?.out(m.text)
    else if (m.type === 'done') { const f = finish; finish = current = null; f?.({ status: m.status, msg: m.msg }) }
  }
}

export const busy = () => finish !== null

export function run(job: { setup: string; code: string; tests: string }, h: Handlers): Promise<Result> {
  if (!worker) boot()
  current = h
  if (!isReady) h.loading(true)
  return new Promise(resolve => { finish = resolve; worker!.postMessage(job) })
}

/** Kill the interpreter (the only way to interrupt an infinite loop); the next run boots a new one. */
export function stop() {
  worker?.terminate()
  worker = null
  const f = finish
  finish = current = null
  f?.({ status: 'stopped', msg: '' })
}

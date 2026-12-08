/// <reference lib="webworker" />
// Python runs here (Pyodide = CPython compiled to WebAssembly), off the UI thread so "Stop" can kill it.
import driver from './py/driver.py?raw'
import lab from './py/lab.py?raw'
import nanograd from './py/nanograd.py?raw'

const PYODIDE = 'https://cdn.jsdelivr.net/pyodide/v0.26.4/full/'

const ready = (async () => {
  const { loadPyodide } = await import(/* @vite-ignore */ PYODIDE + 'pyodide.mjs')
  const py = await loadPyodide({ indexURL: PYODIDE })
  await py.loadPackage('numpy')
  py.FS.writeFile('lab.py', lab)
  py.FS.writeFile('nanograd.py', nanograd)
  py.FS.writeFile('names.txt', await (await fetch(import.meta.env.BASE_URL + 'names.txt')).text())
  const out = (text: string) => postMessage({ type: 'out', text: text + '\n' })
  py.setStdout({ batched: out })
  py.setStderr({ batched: out })
  py.runPython(driver)
  postMessage({ type: 'ready' })
  return py
})()

onmessage = async (e: MessageEvent<{ setup: string; code: string; tests: string }>) => {
  try {
    const py = await ready
    const res = py.globals.get('_run')(e.data.setup, e.data.code, e.data.tests)
    const [status, msg] = res.toJs()
    postMessage({ type: 'done', status, msg })
  } catch (err) {
    postMessage({ type: 'done', status: 'error', msg: `Python runtime failed to load or crashed (it is fetched from a CDN on first use, so check your connection).\n${err}` })
  }
}

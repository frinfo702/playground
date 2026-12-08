// Verifies the course itself: every reference solution must pass its tests, every starter must NOT,
// and every experiment cell must run. Usage: npm run check   (needs `uv`)
import { readFileSync, readdirSync, writeFileSync, mkdtempSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { spawnSync } from 'node:child_process'
import { parseLesson } from '../src/parse.ts'

const root = join(import.meta.dirname, '..')
const only = process.argv[2] ?? ''
const cases: object[] = []
for (const f of readdirSync(join(root, 'src/lessons')).filter(f => f.endsWith('.md') && f.includes(only)).sort()) {
  const l = parseLesson(f.replace('.md', ''), readFileSync(join(root, 'src/lessons', f), 'utf8'))
  for (const b of l.blocks) {
    if (b.t !== 'code') continue
    const name = `${l.id}/${b.id}`
    if (!b.tests) cases.push({ name, kind: 'experiment', setup: b.setup, code: b.starter, tests: '', want: 'ok' })
    else {
      if (!b.solution) { console.error(`${name}: exercise without solution`); process.exit(1) }
      cases.push({ name, kind: 'solution', setup: b.setup, code: b.solution, tests: b.tests, want: 'pass' })
      cases.push({ name, kind: 'starter', setup: b.setup, code: b.starter, tests: b.tests, want: 'notpass' })
    }
  }
}
const file = join(mkdtempSync(join(tmpdir(), 'mlm-')), 'cases.json')
writeFileSync(file, JSON.stringify(cases))
const py = `
import json, sys, time, io, contextlib
sys.path.insert(0, ${JSON.stringify(join(root, 'src/py'))})
from driver import _run
bad = 0
for c in json.load(open(sys.argv[1])):
    buf = io.StringIO(); t = time.time()
    with contextlib.redirect_stdout(buf):
        status, msg = _run(c['setup'], c['code'], c['tests'])
    ok = (status != 'pass') if c['want'] == 'notpass' else (status == c['want'])
    bad += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {time.time()-t:6.1f}s  {c['name']} [{c['kind']}] -> {status}")
    if not ok: print(buf.getvalue()[-1500:], msg)
print('ALL GOOD' if not bad else f'{bad} PROBLEM(S)')
sys.exit(bad > 0)
`
const r = spawnSync('uv', ['run', '-q', '--with', 'numpy', 'python', '-c', py, file], { cwd: join(root, 'public'), stdio: 'inherit' })
process.exit(r.status ?? 1)

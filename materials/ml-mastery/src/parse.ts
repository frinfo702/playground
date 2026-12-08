// Lesson files are markdown with :::blocks. This parser is shared by the site and scripts/check.ts.
export type Block =
  | { t: 'md'; src: string }
  | { t: 'predict'; id: string; q: string; options: string[]; answer: number; why: string }
  | { t: 'reflect'; id: string; q: string; answer: string }
  | {
      t: 'code'; id: string; title: string; prompt: string; setup: string; starter: string
      tests: string; solution: string; hints: string[]; debrief: string
    }
export interface Lesson { id: string; title: string; tagline: string; blocks: Block[] }

export function parseLesson(id: string, src: string): Lesson {
  const lines = src.split('\n')
  const title = (lines.shift() ?? '').replace(/^#\s*/, '')
  let tagline = ''
  while (lines.length && !lines[0].trim()) lines.shift()
  if (lines[0]?.startsWith('> ')) tagline = lines.shift()!.slice(2)

  const blocks: Block[] = []
  const libs: Record<string, string> = {}
  let prose: string[] = []
  const flush = () => {
    if (prose.join('').trim()) blocks.push({ t: 'md', src: prose.join('\n') })
    prose = []
  }

  for (let i = 0; i < lines.length; i++) {
    const open = lines[i].match(/^:::(\w+)\s*(.*)$/)
    if (!open) { prose.push(lines[i]); continue }
    flush()
    const [, kind, attrText] = open
    const attrs: Record<string, string> = {}
    for (const m of attrText.matchAll(/(\w+)=(?:"([^"]*)"|(\S+))/g)) attrs[m[1]] = m[2] ?? m[3]
    // sections: "body" first, then one per `--- name` line
    const sections: [string, string[]][] = [['body', []]]
    for (i++; i < lines.length && lines[i] !== ':::'; i++) {
      const sep = lines[i].match(/^---\s*(\w*)$/)
      if (sep) sections.push([sep[1] || 'after', []])
      else sections[sections.length - 1][1].push(lines[i])
    }
    const all = (name: string) => sections.filter(s => s[0] === name).map(s => s[1].join('\n').trim())
    const get = (name: string) => all(name)[0] ?? ''
    const bid = attrs.id
    if (!bid) throw new Error(`${id}: :::${kind} block without id`)

    if (kind === 'lib') libs[bid] = get('body')
    else if (kind === 'predict') {
      const body = sections[0][1]
      const opts = body.filter(l => /^- \[[ x]\] /.test(l))
      const answer = opts.findIndex(l => l.startsWith('- [x]'))
      if (answer < 0) throw new Error(`${id}/${bid}: no correct option`)
      blocks.push({
        t: 'predict', id: bid, answer, why: get('after'),
        q: body.filter(l => !opts.includes(l)).join('\n').trim(),
        options: opts.map(l => l.slice(6)),
      })
    } else if (kind === 'reflect') blocks.push({ t: 'reflect', id: bid, q: get('body'), answer: get('after') })
    else if (kind === 'code') {
      blocks.push({
        t: 'code', id: bid, title: attrs.title ?? '', prompt: get('body'), setup: get('setup'),
        starter: get('starter'), tests: get('tests'), solution: get('solution'),
        hints: all('hint'), debrief: get('debrief'),
      })
    } else throw new Error(`${id}: unknown block :::${kind}`)
  }
  flush()

  // expand `#use: id` lines in setup: a :::lib body, or an earlier exercise's solution
  const code = (bid: string) => {
    if (bid in libs) return libs[bid]
    const b = blocks.find(b => b.t === 'code' && b.id === bid)
    if (!b || b.t !== 'code') throw new Error(`${id}: #use: ${bid} not found`)
    return b.setup + '\n' + (b.solution || b.starter)
  }
  const expand = (s: string) => s.replace(/^#use: (\S+)$/gm, (_, bid) => code(bid))
  for (const k in libs) libs[k] = expand(libs[k]) // libs first, in order, so a lib can use an earlier lib
  for (const b of blocks) if (b.t === 'code') b.setup = expand(b.setup)
  return { id, title, tagline, blocks }
}

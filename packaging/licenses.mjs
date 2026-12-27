// Collect the license texts of every crate linked into the Windows program.
// node packaging/licenses.mjs OUT
import { execFileSync } from 'node:child_process'
import { existsSync, readdirSync, readFileSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'

const meta = JSON.parse(execFileSync('cargo', ['metadata', '--locked', '--format-version', '1',
  '--filter-platform', 'x86_64-pc-windows-msvc'], { maxBuffer: 1 << 28 }))
const nodes = new Map(meta.resolve.nodes.map(n => [n.id, n]))
const own = new Set(meta.workspace_members)
const used = new Set(), open = [...own]
while (open.length) {
  const id = open.pop()
  if (used.has(id)) continue
  used.add(id)
  for (const d of nodes.get(id).deps) if (d.dep_kinds.some(k => k.kind !== 'dev')) open.push(d.pkg)
}
const texts = new Map(), bare = []
for (const p of meta.packages.filter(p => used.has(p.id) && !own.has(p.id))) {
  const dir = dirname(p.manifest_path), name = `${p.name} ${p.version} (${p.license ?? 'see text'})`
  const files = readdirSync(dir, { withFileTypes: true })
    .filter(f => f.isFile() && /^(licen[cs]e|copying|notice|unlicense|copyright)/i.test(f.name)).map(f => join(dir, f.name))
  if (p.license_file && existsSync(join(dir, p.license_file))) files.push(join(dir, p.license_file))
  if (!files.length) bare.push(`${name}  ${p.repository ?? ''}  ${p.authors.map(a => a.replace(/\s*<.*>/, '')).join(', ')}`)
  for (const f of new Set(files)) {
    const text = readFileSync(f, 'utf8').replace(/\r/g, '').trim()
    texts.set(text, (texts.get(text) ?? new Set()).add(name))
  }
}
let out = 'Licenses of the Rust crates in WT2DCS\n\n'
if (bare.length) out += 'These crates ship no license file. The license is the one named in their manifest.\n\n' + bare.sort().join('\n') + '\n\n'
for (const [text, names] of texts) out += '='.repeat(78) + '\n' + [...names].sort().join('\n') + '\n' + '-'.repeat(78) + '\n' + text + '\n\n'
writeFileSync(process.argv[2], out)
console.log(`${used.size - own.size} crates, ${texts.size} texts, ${bare.length} without a file`)

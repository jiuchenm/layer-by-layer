// 把 posts/*.md 和 pages/*.md 渲染成 docs/ 下的静态页面。
// 用法：npm install && npm run build
import { marked } from 'marked';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.dirname(fileURLToPath(import.meta.url));
const OUT = path.join(ROOT, 'docs');
const SITE = {
  title: '逐层',
  en: 'Layer by Layer',
  tagline: '把深度学习一层一层拆开看',
  description: '一份循序渐进的深度学习笔记。每篇文章先画出概念拓扑，再从上往下把前置知识讲清楚。',
};

// ---------- 小工具 ----------
const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');

function parseFrontMatter(raw) {
  const m = raw.match(/^---\r?\n([\s\S]*?)\r?\n---\r?\n?/);
  if (!m) return { meta: {}, body: raw };
  const meta = {};
  for (const line of m[1].split(/\r?\n/)) {
    const i = line.indexOf(':');
    if (i < 0) continue;
    meta[line.slice(0, i).trim()] = line.slice(i + 1).trim().replace(/^["']|["']$/g, '');
  }
  return { meta, body: raw.slice(m[0].length) };
}

function slugify(text) {
  return text.trim().toLowerCase().replace(/<[^>]+>/g, '').replace(/[^\w一-龥]+/g, '-').replace(/^-|-$/g, '');
}

function render(md) {
  const toc = [];
  const renderer = new marked.Renderer();
  renderer.heading = function ({ tokens, depth }) {
    const html = this.parser.parseInline(tokens);
    const id = slugify(html);
    if (depth === 2) toc.push({ id, html });
    return `<h${depth} id="${id}">${html}</h${depth}>\n`;
  };
  renderer.table = function (token) {
    const cell = (c, tag) => {
      const align = c.align ? ` style="text-align:${c.align}"` : '';
      return `<${tag}${align}>${this.parser.parseInline(c.tokens)}</${tag}>`;
    };
    const head = `<tr>${token.header.map((c) => cell(c, 'th')).join('')}</tr>`;
    const rows = token.rows.map((r) => `<tr>${r.map((c) => cell(c, 'td')).join('')}</tr>`).join('\n');
    return `<div class="table-wrap"><table><thead>${head}</thead><tbody>${rows}</tbody></table></div>\n`;
  };
  const html = marked.parse(md, { renderer, gfm: true });
  return { html, toc };
}

function formatDate(d) {
  const [y, m, day] = d.split('-').map(Number);
  return `${y} 年 ${m} 月 ${day} 日`;
}

// ---------- 每篇文章的封面小图（抽象几何，纯 SVG） ----------
const ART = {
  journey: `<svg viewBox="0 0 320 200" aria-hidden="true"><path d="M30 150 C 90 150, 90 60, 150 60 S 220 140, 290 50" fill="none" stroke="#141413" stroke-width="3" stroke-linecap="round"/><circle cx="30" cy="150" r="11" fill="#141413"/><circle cx="150" cy="60" r="11" fill="#faf9f5" stroke="#141413" stroke-width="3"/><circle cx="290" cy="50" r="11" fill="#141413"/><g fill="#141413" opacity=".85"><rect x="62" y="162" width="14" height="14" rx="3"/><rect x="82" y="162" width="14" height="14" rx="3"/><rect x="102" y="162" width="14" height="14" rx="3"/><rect x="122" y="162" width="14" height="14" rx="3" opacity=".35"/></g></svg>`,
  chip: `<svg viewBox="0 0 320 200" aria-hidden="true"><rect x="95" y="35" width="130" height="130" rx="14" fill="none" stroke="#141413" stroke-width="3"/><rect x="118" y="58" width="84" height="48" rx="6" fill="#141413"/><rect x="118" y="116" width="38" height="28" rx="6" fill="#faf9f5" stroke="#141413" stroke-width="3"/><rect x="164" y="116" width="38" height="28" rx="6" fill="#faf9f5" stroke="#141413" stroke-width="3"/><g stroke="#141413" stroke-width="3" stroke-linecap="round"><path d="M70 65h25M70 100h25M70 135h25M225 65h25M225 100h25M225 135h25M125 10v25M160 10v25M195 10v25M125 165v25M160 165v25M195 165v25"/></g></svg>`,
  attention: `<svg viewBox="0 0 320 200" aria-hidden="true"><g fill="#141413"><circle cx="50" cy="100" r="10"/></g><g stroke="#141413" stroke-linecap="round"><path d="M60 100 L250 30" stroke-width="1" opacity=".25"/><path d="M60 100 L250 58" stroke-width="4"/><path d="M60 100 L250 86" stroke-width="1" opacity=".25"/><path d="M60 100 L250 114" stroke-width="3"/><path d="M60 100 L250 142" stroke-width="1" opacity=".25"/><path d="M60 100 L250 170" stroke-width="2"/></g><g><rect x="250" y="20" width="22" height="20" rx="4" fill="none" stroke="#141413" stroke-width="2" opacity=".4"/><rect x="250" y="48" width="22" height="20" rx="4" fill="#141413"/><rect x="250" y="76" width="22" height="20" rx="4" fill="none" stroke="#141413" stroke-width="2" opacity=".4"/><rect x="250" y="104" width="22" height="20" rx="4" fill="#141413"/><rect x="250" y="132" width="22" height="20" rx="4" fill="none" stroke="#141413" stroke-width="2" opacity=".4"/><rect x="250" y="160" width="22" height="20" rx="4" fill="#141413"/></g></svg>`,
  mesh: `<svg viewBox="0 0 320 200" aria-hidden="true"><g stroke="#141413" stroke-width="2" opacity=".55" fill="none"><path d="M80 50 L240 50 L240 150 L80 150 Z"/><path d="M80 50 L240 150M240 50 L80 150M160 30 L160 170M80 50 L160 170M240 50 L160 170M80 150 L160 30M240 150 L160 30"/></g><g fill="#141413"><circle cx="80" cy="50" r="13"/><circle cx="240" cy="50" r="13"/><circle cx="80" cy="150" r="13"/><circle cx="240" cy="150" r="13"/></g><g fill="#faf9f5" stroke="#141413" stroke-width="3"><circle cx="160" cy="30" r="11"/><circle cx="160" cy="170" r="11"/></g></svg>`,
  system: `<svg viewBox="0 0 320 200" aria-hidden="true"><g fill="none" stroke="#141413" stroke-width="3"><rect x="40" y="36" width="240" height="34" rx="8"/><rect x="40" y="83" width="240" height="34" rx="8"/><rect x="40" y="130" width="240" height="34" rx="8"/></g><g fill="#141413"><rect x="52" y="46" width="60" height="14" rx="4"/><rect x="120" y="46" width="34" height="14" rx="4" opacity=".4"/><rect x="52" y="93" width="34" height="14" rx="4" opacity=".4"/><rect x="94" y="93" width="96" height="14" rx="4"/><rect x="52" y="140" width="130" height="14" rx="4"/><rect x="190" y="140" width="40" height="14" rx="4" opacity=".4"/><circle cx="262" cy="53" r="5"/><circle cx="262" cy="100" r="5"/><circle cx="262" cy="147" r="5"/></g></svg>`,
  lens: `<svg viewBox="0 0 320 200" aria-hidden="true"><g fill="#141413"><rect x="40" y="44" width="120" height="12" rx="6"/><rect x="40" y="72" width="170" height="12" rx="6" opacity=".35"/><rect x="40" y="100" width="90" height="12" rx="6"/><rect x="40" y="128" width="150" height="12" rx="6" opacity=".35"/><rect x="40" y="156" width="110" height="12" rx="6" opacity=".35"/></g><circle cx="214" cy="96" r="44" fill="#faf9f5" stroke="#141413" stroke-width="4"/><path d="M246 128 L284 166" stroke="#141413" stroke-width="7" stroke-linecap="round"/><path d="M194 97 l14 14 l28 -30" fill="none" stroke="#141413" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/></svg>`,
  graph: `<svg viewBox="0 0 320 200" aria-hidden="true"><g stroke="#141413" stroke-width="3" fill="none"><path d="M70 60 L150 100 L70 140M150 100 L230 60M150 100 L230 140M230 60 L280 100 L230 140"/></g><g fill="#141413"><circle cx="70" cy="60" r="12"/><circle cx="70" cy="140" r="12"/><circle cx="280" cy="100" r="12"/></g><g fill="#faf9f5" stroke="#141413" stroke-width="3"><rect x="134" y="84" width="32" height="32" rx="7"/><rect x="214" y="44" width="32" height="32" rx="7"/><rect x="214" y="124" width="32" height="32" rx="7"/></g></svg>`,
  split: `<svg viewBox="0 0 320 200" aria-hidden="true"><g fill="#141413"><rect x="44" y="40" width="50" height="120" rx="8"/><rect x="104" y="40" width="50" height="120" rx="8" opacity=".75"/><rect x="164" y="40" width="50" height="120" rx="8" opacity=".5"/><rect x="224" y="40" width="50" height="120" rx="8" opacity=".28"/></g><g stroke="#faf9f5" stroke-width="4"><path d="M44 80h230M44 120h230"/></g></svg>`,
  fork: `<svg viewBox="0 0 320 200" aria-hidden="true"><g fill="none" stroke="#141413" stroke-width="4" stroke-linecap="round"><path d="M40 100 H120 C160 100 160 55 200 55 H280"/><path d="M120 100 C160 100 160 145 200 145 H280" stroke-dasharray="2 10"/></g><g fill="#141413"><circle cx="40" cy="100" r="11"/><circle cx="280" cy="55" r="11"/></g><circle cx="280" cy="145" r="11" fill="#faf9f5" stroke="#141413" stroke-width="3"/><rect x="108" y="88" width="24" height="24" rx="6" fill="#faf9f5" stroke="#141413" stroke-width="3"/></svg>`,
};
const TILE_COLORS = ['clay', 'oat', 'sky', 'olive', 'cactus', 'heather'];

// ---------- 页面骨架 ----------
function layout({ title, description, root, body, bodyClass = '' }) {
  return `<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>${esc(title)}</title>
<meta name="description" content="${esc(description)}">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Noto+Serif+SC:wght@500;600;700&family=Source+Serif+4:opsz,wght@8..60,500;8..60,600&display=swap" rel="stylesheet">
<link rel="stylesheet" href="${root}assets/style.css">
</head>
<body class="${bodyClass}">
<header class="site-header">
  <div class="wrap header-inner">
    <a class="brand" href="${root}"><span class="brand-mark" aria-hidden="true"></span><span class="brand-zh">${SITE.title}</span><span class="brand-en">${SITE.en}</span></a>
    <nav class="nav"><a href="${root}">文章</a><a href="${root}about/">关于</a></nav>
  </div>
</header>
<main>
${body}
</main>
<footer class="site-footer">
  <div class="wrap footer-inner">
    <div><span class="brand-zh">${SITE.title}</span> <span class="brand-en">${SITE.en}</span><p>${SITE.tagline}。</p></div>
    <p class="footer-note">学习笔记，难免有错。文中的性能数字均来自各项目的公开文档，以原文为准。</p>
  </div>
</footer>
</body>
</html>
`;
}

function card(post, root, i) {
  const color = TILE_COLORS[i % TILE_COLORS.length];
  return `<a class="card" href="${root}posts/${post.slug}/">
  <div class="card-art tile-${color}">${ART[post.meta.art] || ART.system}</div>
  <div class="card-body">
    <div class="card-meta"><span>${esc(post.meta.series || '笔记')}${post.meta.part ? ` · 第 ${esc(post.meta.part)} 篇` : ''}</span><span>${formatDate(post.meta.date)}</span></div>
    <h3>${esc(post.meta.title)}</h3>
    <p>${esc(post.meta.summary || '')}</p>
  </div>
</a>`;
}

// ---------- 读取文章 ----------
const postsDir = path.join(ROOT, 'posts');
const posts = fs.readdirSync(postsDir).filter((f) => f.endsWith('.md')).sort().map((f) => {
  const { meta, body } = parseFrontMatter(fs.readFileSync(path.join(postsDir, f), 'utf8'));
  return { slug: f.replace(/\.md$/, '').replace(/^\d+-/, ''), meta, body, file: f };
});

fs.rmSync(OUT, { recursive: true, force: true });
fs.mkdirSync(path.join(OUT, 'assets'), { recursive: true });
fs.copyFileSync(path.join(ROOT, 'assets', 'style.css'), path.join(OUT, 'assets', 'style.css'));
fs.writeFileSync(path.join(OUT, '.nojekyll'), '');

// ---------- 文章页 ----------
posts.forEach((post, i) => {
  const { html, toc } = render(post.body);
  const prev = posts[i - 1];
  const next = posts[i + 1];
  const root = '../../';
  const words = post.body.replace(/```[\s\S]*?```/g, '').replace(/<[^>]+>/g, '').replace(/\s+/g, '').length;
  const minutes = Math.max(3, Math.round(words / 450));
  const tocHtml = toc.length
    ? `<nav class="toc" aria-label="本文目录"><div class="toc-title">本文目录</div><ol>${toc.map((t) => `<li><a href="#${t.id}">${t.html}</a></li>`).join('')}</ol></nav>`
    : '';
  const body = `<article class="post">
  <header class="post-header wrap-narrow">
    <div class="post-kicker">${esc(post.meta.series || '笔记')}${post.meta.part ? ` · 第 ${esc(post.meta.part)} 篇` : ''}</div>
    <h1>${esc(post.meta.title)}</h1>
    <p class="post-summary">${esc(post.meta.summary || '')}</p>
    <div class="post-meta"><span>${formatDate(post.meta.date)}</span><span>约 ${minutes} 分钟读完</span></div>
  </header>
  <div class="post-art wrap-narrow"><div class="tile-${TILE_COLORS[i % TILE_COLORS.length]}">${ART[post.meta.art] || ART.system}</div></div>
  <div class="post-body wrap-narrow">
${tocHtml}
${html}
  </div>
  <nav class="post-nav wrap-narrow">
    ${prev ? `<a class="post-nav-item" href="${root}posts/${prev.slug}/"><span>上一篇</span><strong>${esc(prev.meta.title)}</strong></a>` : '<span></span>'}
    ${next ? `<a class="post-nav-item next" href="${root}posts/${next.slug}/"><span>下一篇</span><strong>${esc(next.meta.title)}</strong></a>` : '<span></span>'}
  </nav>
</article>`;
  const dir = path.join(OUT, 'posts', post.slug);
  fs.mkdirSync(dir, { recursive: true });
  fs.writeFileSync(path.join(dir, 'index.html'), layout({ title: `${post.meta.title} · ${SITE.title}`, description: post.meta.summary || SITE.description, root, body }));
});

// ---------- 首页 ----------
{
  const seriesNames = [...new Set(posts.map((p) => p.meta.series || '笔记'))].reverse(); // 新系列排在前面
  const sections = seriesNames.map((name) => {
    const items = posts.filter((p) => (p.meta.series || '笔记') === name);
    return `<section class="series wrap">
  <div class="series-head"><h2>${esc(name)}</h2><p>${items.length} 篇 · 建议按顺序读</p></div>
  <div class="cards">${items.map((p) => card(p, './', posts.indexOf(p))).join('\n')}</div>
</section>`;
  }).join('\n');
  const body = `<section class="hero wrap">
  <h1>${SITE.tagline}</h1>
  <p>${SITE.description}</p>
</section>
${sections}`;
  fs.writeFileSync(path.join(OUT, 'index.html'), layout({ title: `${SITE.title} ${SITE.en}`, description: SITE.description, root: './', body, bodyClass: 'home' }));
}

// ---------- 独立页面（关于等） ----------
const pagesDir = path.join(ROOT, 'pages');
for (const f of fs.readdirSync(pagesDir).filter((x) => x.endsWith('.md'))) {
  const { meta, body: md } = parseFrontMatter(fs.readFileSync(path.join(pagesDir, f), 'utf8'));
  const { html } = render(md);
  const body = `<article class="post"><header class="post-header wrap-narrow"><h1>${esc(meta.title)}</h1></header><div class="post-body wrap-narrow">${html}</div></article>`;
  const dir = path.join(OUT, f.replace(/\.md$/, ''));
  fs.mkdirSync(dir, { recursive: true });
  fs.writeFileSync(path.join(dir, 'index.html'), layout({ title: `${meta.title} · ${SITE.title}`, description: SITE.description, root: '../', body }));
}

console.log(`built ${posts.length} posts -> ${path.relative(ROOT, OUT)}/`);

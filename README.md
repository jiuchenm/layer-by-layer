# 逐层 Layer by Layer

一个循序渐进的深度学习学习笔记站点。每篇文章先画出概念拓扑，再从上往下把前置知识讲清楚。

## 目录

- `posts/`：文章，Markdown。文件名 `NN-slug.md`，按编号排序，编号不出现在网址里。
- `pages/`：独立页面（如"关于"）。
- `assets/style.css`：样式。
- `build.mjs`：构建脚本，把上面的内容渲染到 `docs/`。
- `docs/`：构建产物，GitHub Pages 从这里发布。需要提交。

## 写一篇新文章

1. 在 `posts/` 下新建 `06-some-topic.md`，开头写：

   ```
   ---
   title: 标题
   summary: 一两句摘要
   date: 2026-12-02
   series: 系列名
   part: 1
   art: journey
   ---
   ```

   `art` 是封面小图，可选 `journey`、`chip`、`attention`、`mesh`、`system`。同一个 `series` 的文章会在首页归到一组。

2. 构建并提交：

   ```
   npm install     # 只需要第一次
   npm run build
   git add -A && git commit -m "新文章" && git push
   ```

## 文章里可用的图解组件

正文是 Markdown，可以直接嵌 HTML。样式里准备了几种组件（HTML 块内部不要留空行）：

- `figure` + `topo-row` + `pill`：概念拓扑。`pill known` 是已经会的，`pill new` 是本文讲的，`pill later` 是后面讲的。
- `figure` + `flow` + `step`：流程图。
- `figure` + `stack` + `layer`：分层图。
- `aside`：旁注。
- `takeaway`：文末小结。

写法参考 `posts/` 里已有的文章。

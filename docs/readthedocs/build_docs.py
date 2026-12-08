#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Read the Docs 全仓文档自动扫描、源树生成、静态门户集成与产物校验脚本。

核心设计：
    1. 不在仓库内复制 Markdown 副本，所有源码、guides、dayXX 课程、QingTian 与
       Speed-Demon 文档保持单一事实源。
    2. 构建期（prepare）自动调用并复用 scripts/sync_docs_catalog.py 的阶段元数据，
       动态扫描全部文档并生成 Sphinx 源树（docs/readthedocs/build/src）。
    3. 发布期（publish）将原离线交互门户（docs/index.html + assets + data）与全部
       交互式 Slides HTML / SVG 同步到输出目录，并对输出副本做站内链接适配与断链校验。

用法：
    python docs/readthedocs/build_docs.py prepare
    python docs/readthedocs/build_docs.py publish --html <output_html_dir>
    python docs/readthedocs/build_docs.py build [--html <output_html_dir>]
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import urllib.parse
from pathlib import Path
from typing import Any

RTD_DIR = Path(__file__).resolve().parent
REPO_ROOT = RTD_DIR.parents[1]
BUILD_DIR = RTD_DIR / "build"
BUILD_SRC = BUILD_DIR / "src"
BUILD_DOCTREES = BUILD_DIR / "doctrees"
DEFAULT_HTML_OUT = BUILD_DIR / "html"
GITHUB_REPO_URL = "https://github.com/zixiliuyue/cuda_learning"
GITHUB_BRANCH = "main"

# 复用仓库现有目录元数据，避免在两处重复维护 14 阶段与 Speed-Demon 映射表
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import sync_docs_catalog as catalog_sync  # noqa: E402

EXCLUDED_SCAN_DIRS = set(catalog_sync.EXCLUDED_DIRS) | {".venv", "docs"}
IMAGE_SUFFIXES = {".svg", ".png", ".jpg", ".jpeg", ".gif", ".webp"}


def read_title(md_path: Path) -> str:
    """从 Markdown 首个一级标题提取展示标题，缺省时退回文件名。"""
    text = catalog_sync.read_text(md_path)
    for line in text.splitlines():
        if line.startswith("# "):
            return catalog_sync.strip_md(line[2:])
    return md_path.stem


def _mask_code_regions(text: str) -> tuple[str, list[str]]:
    """隔离围栏代码块与行内代码，防止链接改写误伤代码示例中的括号表达式。"""
    tokens: list[str] = []

    def stash(raw: str) -> str:
        idx = len(tokens)
        tokens.append(raw)
        return f"\x00CODE_TOKEN_{idx}\x00"

    # 第一步：逐行识别围栏代码块（``` 或 ~~~），兼容不同长度闭合围栏
    out_lines: list[str] = []
    lines = text.splitlines(keepends=True)
    in_fence = False
    fence_char = ""
    fence_len = 0
    fence_buf: list[str] = []

    for line in lines:
        stripped = line.lstrip(" ")
        if not in_fence:
            m = re.match(r"^(`{3,}|~{3,})(.*)$", stripped.rstrip("\r\n"))
            if m and len(line) - len(stripped) <= 3:
                in_fence = True
                fence_char = m.group(1)[0]
                fence_len = len(m.group(1))
                fence_buf = [line]
                continue
            out_lines.append(line)
        else:
            fence_buf.append(line)
            close_m = re.match(rf"^{re.escape(fence_char)}{{{fence_len},}}[ \t]*$", stripped.rstrip("\r\n"))
            if close_m:
                out_lines.append(stash("".join(fence_buf)))
                in_fence = False
                fence_buf = []

    if in_fence and fence_buf:
        out_lines.append(stash("".join(fence_buf)))

    masked = "".join(out_lines)

    # 第二步：屏蔽单行或多反引号包裹的行内代码
    masked = re.sub(r"(`+)(?:(?!\1).)+?\1", lambda m: stash(m.group(0)), masked, flags=re.DOTALL)
    return masked, tokens


def _restore_code_regions(text: str, tokens: list[str]) -> str:
    """还原先前隔离的代码片段占位符。"""
    return re.sub(r"\x00CODE_TOKEN_(\d+)\x00", lambda m: tokens[int(m.group(1))], text)


def _split_target_fragment(target: str) -> tuple[str, str]:
    """拆出链接路径与 #anchor / ?query 尾部片段。"""
    for idx, ch in enumerate(target):
        if ch in ("#", "?"):
            return target[:idx], target[idx:]
    return target, ""


def _github_url(rel_repo_path: str, is_dir: bool = False, fragment: str = "") -> str:
    """将仓库相对路径映射为 GitHub 在线浏览地址。"""
    kind = "tree" if is_dir else "blob"
    encoded = urllib.parse.quote(rel_repo_path.lstrip("/"), safe="/:._-~")
    return f"{GITHUB_REPO_URL}/{kind}/{GITHUB_BRANCH}/{encoded}{fragment}"


def sanitize_docutils_transitions(text: str) -> str:
    """
    清理会导致 docutils 报错的冗余 Markdown 分割线（--- / *** / ___）。

    docutils 不允许章节开头出现过渡线（如紧跟在 # 标题后）、文档末尾以过渡线收尾，
    或连续两条过渡线之间没有正文块。该函数在已隔离代码块后运行，不改动源码块及 Setext 标题。
    """
    lines = text.splitlines()
    out: list[str] = []
    has_body_in_section = False
    pending_hr = False

    for idx, line in enumerate(lines):
        stripped = line.strip()
        prev_non_empty = bool(out and out[-1].strip())
        # 仅当上一行为空行（或位于文件首行）时，---/*** /___ 才是水平分割线而非 Setext 二级标题下划线
        is_hr = (not prev_non_empty) and bool(re.match(r"^(?:-{3,}|\*{3,}|_{3,})$", stripped))

        if not stripped:
            out.append(line)
            continue

        if re.match(r"^#{1,6}\s+", stripped):
            # 新章节开始前若刚保留过孤立 HR 且无正文跟进，也可安全丢弃或保留；关键是章节后重新置 False
            has_body_in_section = False
            pending_hr = False
            out.append(line)
            continue

        if is_hr:
            if not has_body_in_section or pending_hr:
                continue
            pending_hr = True
            has_body_in_section = False
            out.append(line)
            continue

        has_body_in_section = True
        pending_hr = False
        out.append(line)

    # 剥离文档末尾孤立的分割线，防止触发 "Document may not end with a transition"
    while out and (not out[-1].strip() or re.match(r"^(?:-{3,}|\*{3,}|_{3,})$", out[-1].strip())):
        if not out[-1].strip():
            out.pop()
            continue
        prev_line_blank = len(out) == 1 or not out[-2].strip()
        if prev_line_blank:
            out.pop()
            continue
        break

    return "\n".join(out) + ("\n" if text.endswith("\n") else "")


def rewrite_markdown_links(text: str, src_md: Path, included_mds: set[str]) -> tuple[str, list[str]]:
    """
    将 Markdown 中的仓库相对链接与本地 Windows file:// 链接适配为 Read the Docs 可访问地址。

    规则：
    - 站内收录的 .md 文档：保持相对路径，由 MyST/Sphinx 编译为站内 .html 跳转
    - 站内目录且含 README.md：自动补全为相对 README.md
    - 交互式 Slides HTML / docs/index.html：转为原生 <a href="..."> 以避免 Sphinx 报未知文档警告
    - 非文档源码文件（.cu/.py/.go/.bat 等）及 file:///f:/code/cuda_learning/...：转为 GitHub 对应行号链接
    - 失效本地路径：退化为纯文本并记录告警，避免阻塞构建或产生 404
    """
    warnings: list[str] = []
    masked, tokens = _mask_code_regions(text)
    masked = sanitize_docutils_transitions(masked)
    link_re = re.compile(r"(!?)\[([^\]]*)\]\(([^)\s]+)\)")

    def replace_match(match: re.Match[str]) -> str:
        prefix, label, raw_target = match.groups()
        is_image = prefix == "!"

        # 外链、锚点与邮件链接原样保留
        if re.match(r"^(https?:|mailto:|data:|#)", raw_target, flags=re.IGNORECASE):
            return match.group(0)

        # 兼容历史文档中的 Windows 本地 file:///f:/code/cuda_learning/... 链接
        win_m = re.match(r"^file:///([a-zA-Z]:)?/?f:/code/cuda_learning/(.+)$", raw_target, flags=re.IGNORECASE)
        if not win_m:
            win_m = re.match(r"^file:///f:/code/cuda_learning/(.+)$", raw_target, flags=re.IGNORECASE)
        if win_m:
            repo_part = win_m.group(win_m.lastindex or 1)
            path_part, frag = _split_target_fragment(repo_part)
            decoded_repo = urllib.parse.unquote(path_part)
            abs_target = (REPO_ROOT / decoded_repo).resolve()
            if abs_target.is_file():
                rel_repo = abs_target.relative_to(REPO_ROOT).as_posix()
                if rel_repo in included_mds:
                    rel_link = os.path.relpath(abs_target, src_md.parent).replace(os.sep, "/")
                    return f"{prefix}[{label}]({urllib.parse.quote(rel_link, safe='/:._-~')}{frag})"
                return f"{prefix}[{label}]({_github_url(rel_repo, is_dir=False, fragment=frag)})"
            return f"{prefix}[{label}]({_github_url(decoded_repo, is_dir=False, fragment=frag)})"

        if raw_target.startswith("file://"):
            return label

        path_part, frag = _split_target_fragment(raw_target)
        if not path_part:
            return match.group(0)

        decoded_rel = urllib.parse.unquote(path_part)
        abs_target = (src_md.parent / decoded_rel).resolve()

        # 防止越界引用仓库外部路径
        try:
            rel_repo = abs_target.relative_to(REPO_ROOT).as_posix()
        except ValueError:
            warnings.append(f"{src_md.relative_to(REPO_ROOT).as_posix()}: 越界链接 {raw_target}")
            return label

        if not abs_target.exists():
            warnings.append(f"{src_md.relative_to(REPO_ROOT).as_posix()}: 缺失目标 {raw_target}")
            return label

        if is_image:
            if abs_target.is_file() and abs_target.suffix.lower() in IMAGE_SUFFIXES:
                rel_img = os.path.relpath(abs_target, src_md.parent).replace(os.sep, "/")
                return f"![{label}]({urllib.parse.quote(rel_img, safe='/:._-~')}{frag})"
            return match.group(0)

        # 1. 目标是已纳入 Sphinx 的 Markdown 文档
        if abs_target.is_file() and rel_repo in included_mds:
            rel_link = os.path.relpath(abs_target, src_md.parent).replace(os.sep, "/")
            return f"[{label}]({urllib.parse.quote(rel_link, safe='/:._-~')}{frag})"

        # 2. 目标是目录：优先链接目录内的 README.md，否则跳 GitHub 目录页
        if abs_target.is_dir():
            readme_cand = abs_target / "README.md"
            if readme_cand.is_file():
                rel_readme_repo = readme_cand.relative_to(REPO_ROOT).as_posix()
                if rel_readme_repo in included_mds:
                    rel_link = os.path.relpath(readme_cand, src_md.parent).replace(os.sep, "/")
                    return f"[{label}]({urllib.parse.quote(rel_link, safe='/:._-~')}{frag})"
            return f"[{label}]({_github_url(rel_repo, is_dir=True, fragment=frag)})"

        # 3. 目标是仓库内交互式 Slides HTML 或离线门户入口：使用纯 HTML <a> 确保 Sphinx 零告警且直接可点
        if abs_target.is_file() and (
            abs_target.name.endswith("_slides.html") or rel_repo == "docs/index.html"
        ):
            rel_html = os.path.relpath(abs_target, src_md.parent).replace(os.sep, "/")
            safe_href = urllib.parse.quote(rel_html, safe="/:._-~") + frag
            return f'<a href="{safe_href}" target="_blank" rel="noopener noreferrer">{label}</a>'

        # 4. 其余仓库源码文件（.cu/.py/.go/.bat/.yml 等）统一跳转到 GitHub
        return f"[{label}]({_github_url(rel_repo, is_dir=False, fragment=frag)})"

    rewritten = link_re.sub(replace_match, masked)
    return _restore_code_regions(rewritten, tokens), warnings


def discover_repo_docs() -> dict[str, Any]:
    """动态扫描全仓文档、交互式 Slides 与图片资产，保证新增内容自动被收录。"""
    root_readme = REPO_ROOT / "README.md"
    guides = sorted((REPO_ROOT / "docs" / "guides").glob("*.md"), key=lambda p: p.name.lower())
    compliance = sorted((REPO_ROOT / "docs" / "compliance").glob("*.md"), key=lambda p: p.name.lower())
    common_docs = sorted((REPO_ROOT / "common").rglob("*.md"), key=lambda p: p.as_posix().lower())

    # 扫描所有 dayXX_* 目录（按天数数值升序）
    day_dirs = sorted(
        (d for d in REPO_ROOT.iterdir() if d.is_dir() and re.match(r"^day(\d+)_", d.name)),
        key=lambda p: int(re.match(r"^day(\d+)_", p.name).group(1)),
    )
    days: list[dict[str, Any]] = []
    for d in day_dirs:
        day_num = int(re.match(r"^day(\d+)_", d.name).group(1))
        stage = catalog_sync.find_stage(day_num)
        mds = sorted(d.glob("*.md"), key=lambda p: (0 if p.name == "README.md" else 1, p.name.lower()))
        readme = d / "README.md" if (d / "README.md").is_file() else (mds[0] if mds else None)
        topics = [p for p in mds if p != readme]
        slides = sorted(
            list(d.glob("*_slides.html")) + list((d / "assets").glob("*_slides.html")),
            key=lambda p: p.as_posix().lower(),
        )
        diagrams = (
            sorted(
                [p for p in (d / "assets").iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES],
                key=lambda p: p.name.lower(),
            )
            if (d / "assets").is_dir()
            else []
        )
        days.append({
            "day": day_num,
            "dir": d.name,
            "stageId": stage["id"],
            "title": read_title(readme) if readme else d.name,
            "mds": mds,
            "readme": readme,
            "topics": topics,
            "slides": slides,
            "diagrams": diagrams,
        })

    # 扫描 QingTian 平台文档（排除 node_modules 等构建目录）
    qt_root = REPO_ROOT / "QingTian"
    qt_mds = [
        p
        for p in sorted(qt_root.rglob("*.md"), key=lambda p: p.as_posix().lower())
        if not any(part in catalog_sync.EXCLUDED_DIRS for part in p.parts)
    ] if qt_root.is_dir() else []
    qt_ordered: list[Path] = []
    for preferred in (qt_root / "README.md", qt_root / "plan.md"):
        if preferred in qt_mds:
            qt_ordered.append(preferred)
    qt_ordered.extend(p for p in qt_mds if p not in qt_ordered)

    # 扫描 Speed-Demon 三部曲全部文档
    speed_demon: list[dict[str, Any]] = []
    for meta in catalog_sync.SPEED_DEMON_PROJECTS:
        sdir = REPO_ROOT / meta["dir"]
        if not sdir.is_dir():
            continue
        top_mds: list[Path] = []
        for fname in ("README.md", "QUICKSTART.md", "CHEATSHEET.md"):
            cand = sdir / fname
            if cand.is_file():
                top_mds.append(cand)
        other_top = sorted(
            [p for p in sdir.glob("*.md") if p not in top_mds],
            key=lambda p: p.name.lower(),
        )
        top_mds.extend(other_top)

        chapters: list[dict[str, Any]] = []
        for sub in sorted(x for x in sdir.iterdir() if x.is_dir() and x.name not in catalog_sync.EXCLUDED_DIRS and not x.name.startswith(".")):
            sub_mds = sorted(
                [
                    p
                    for p in sub.rglob("*.md")
                    if p.is_file() and not any(part in catalog_sync.EXCLUDED_DIRS for part in p.parts)
                ],
                key=lambda p: (0 if p.name == "README.md" else 1, p.as_posix().lower()),
            )
            if not sub_mds:
                continue
            chapters.append({
                "dir": sub.name,
                "label": catalog_sync.CHAPTER_LABELS.get(sub.name, sub.name),
                "mds": sub_mds,
            })
        speed_demon.append({
            **meta,
            "topMds": top_mds,
            "chapters": chapters,
        })

    # 收集全仓图片资产，确保 Sphinx 源树下所有相对图片引用均存在
    images: list[Path] = []
    for p in sorted(REPO_ROOT.rglob("*"), key=lambda x: x.as_posix().lower()):
        if not p.is_file() or p.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        rel_parts = p.relative_to(REPO_ROOT).parts
        if any(part in catalog_sync.EXCLUDED_DIRS or part == ".venv" for part in rel_parts):
            continue
        if len(rel_parts) >= 2 and rel_parts[0] == "docs" and rel_parts[1] == "readthedocs":
            continue
        images.append(p)

    slides = [s for d in days for s in d["slides"]]

    all_md_paths: list[Path] = [root_readme, *guides, *compliance, *common_docs, *qt_ordered]
    for d in days:
        all_md_paths.extend(d["mds"])
    for sd in speed_demon:
        all_md_paths.extend(sd["topMds"])
        for ch in sd["chapters"]:
            all_md_paths.extend(ch["mds"])

    included_mds = {p.relative_to(REPO_ROOT).as_posix() for p in all_md_paths if p.is_file()}

    return {
        "rootReadme": root_readme,
        "guides": guides,
        "compliance": compliance,
        "commonDocs": common_docs,
        "days": days,
        "qingtian": qt_ordered,
        "speedDemon": speed_demon,
        "images": images,
        "slides": slides,
        "allMdPaths": [p for p in all_md_paths if p.is_file()],
        "includedMds": included_mds,
    }


def _docname(path: Path) -> str:
    """将仓库内 .md 文件路径转为 Sphinx 文档名（不含 .md 后缀的 POSIX 路径）。"""
    return path.relative_to(REPO_ROOT).with_suffix("").as_posix()


def _write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _generate_toctree(entries: list[str], maxdepth: int = 2, caption: str | None = None) -> str:
    """生成标准 MyST toctree 指令块。"""
    lines = ["```{toctree}"]
    lines.append(f":maxdepth: {maxdepth}")
    if caption:
        lines.append(f":caption: {caption}")
    lines.append("")
    lines.extend(entries)
    lines.append("```")
    return "\n".join(lines)


def generate_index_pages(info: dict[str, Any]) -> None:
    """根据当前扫描结果动态生成站点首页与各板块目录页（自动纳新）。"""
    sections_dir = BUILD_SRC / "sections"
    sections_dir.mkdir(parents=True, exist_ok=True)

    days = info["days"]
    total_slides = len(info["slides"])
    total_diagrams = sum(len(d["diagrams"]) for d in days)
    total_sd_mds = sum(len(sd["topMds"]) + sum(len(c["mds"]) for c in sd["chapters"]) for sd in info["speedDemon"])

    # 1. 站点总入口 index.md
    index_md = f"""# CUDA & AI Infra 工程知识库

欢迎来到 **CUDA & AI Infra 工程知识库** 在线文档站点。本站点由 Read the Docs 在每次代码推送后自动扫描全仓构建生成，完整收录仓内指南、{len(days)} 天课程、深度专题、QingTian 算力平台与 Speed-Demon 性能三部曲文档。

<div class="rtd-summary-grid">
  <div class="rtd-summary-card">
    <h3>CUDA &amp; AI Infra {len(days)} 天课程</h3>
    <p>覆盖 {len(catalog_sync.STAGES)} 个阶段、{sum(len(d['mds']) for d in days)} 篇课程与深度专题文档，配套 {total_diagrams} 张 SVG 架构图与 {total_slides} 套交互式演示。</p>
  </div>
  <div class="rtd-summary-card">
    <h3>QingTian 算力调度平台</h3>
    <p>Go + Vue 3 / Arco Design + K8s/Volcano 调度系统，收录 {len(info['qingtian'])} 篇架构、调度器与优化设计文档。</p>
  </div>
  <div class="rtd-summary-card">
    <h3>Speed-Demon 性能三部曲</h3>
    <p>CUDA / Python / Go 三语言系统化性能调优手册，共 {total_sd_mds} 篇专题与排障决策树（含 Mermaid 渲染）。</p>
  </div>
  <div class="rtd-summary-card">
    <h3>交互式全景门户</h3>
    <p>集成 Ctrl+K 全局检索、94 天学习进度勾选与演示画廊，可在 <a href="docs/index.html">全仓交互门户</a> 中浏览。</p>
  </div>
</div>

{_generate_toctree([
    "README",
    "sections/guides",
    "sections/curriculum",
    "sections/qingtian",
    "sections/speed_demon",
    "sections/common",
    "sections/compliance",
], maxdepth=2, caption="全仓文档导航")}
"""
    _write_text(BUILD_SRC / "index.md", index_md)

    # 2. 指南与速查目录页
    guides_md = "# 学习大纲与速查指南\n\n收录 `docs/guides/` 下全部核心大纲、14 阶段自检清单、API 速查表与踩坑指南：\n\n"
    guides_md += _generate_toctree([f"../{_docname(p)}" for p in info["guides"]], maxdepth=2)
    _write_text(sections_dir / "guides.md", guides_md + "\n")

    # 3. 14 阶段课程总览与分阶段页面
    stage_entries: list[str] = []
    days_by_stage: dict[int, list[dict[str, Any]]] = {}
    for d in days:
        days_by_stage.setdefault(d["stageId"], []).append(d)

    for st in catalog_sync.STAGES:
        sid = st["id"]
        stage_slug = f"stage_{sid:02d}"
        stage_entries.append(stage_slug)
        st_days = days_by_stage.get(sid, [])
        doc_entries: list[str] = []
        table_rows = ["| 天数 | 课程主文档 | 深度专题 / 图解 |", "| :--- | :--- | :--- |"]
        for d in st_days:
            day_label = f"Day {d['day']:02d}"
            readme_doc = f"../{_docname(d['readme'])}" if d["readme"] else ""
            if d["readme"]:
                doc_entries.append(readme_doc)
            for t in d["topics"]:
                doc_entries.append(f"../{_docname(t)}")
            topic_links = [f"[{read_title(t)}](../{t.relative_to(REPO_ROOT).as_posix()})" for t in d["topics"]]
            for s in d["slides"]:
                rel_s = s.relative_to(REPO_ROOT).as_posix()
                topic_links.append(f'<a href="../{rel_s}" target="_blank" rel="noopener noreferrer">🎬 交互演示</a>')
            readme_cell = f"[{d['title']}](../{d['readme'].relative_to(REPO_ROOT).as_posix()})" if d["readme"] else d["dir"]
            table_rows.append(f"| **{day_label}** | {readme_cell} | {' · '.join(topic_links) if topic_links else '—'} |")

        stage_md = (
            f"# 第 {sid:02d} 阶段 · {st['name']} ({st['en']})\n\n"
            f"> **范围**：Day {st['days'][0]:02d}–{st['days'][1]:02d} · **主题**：{st['tag']}\n\n"
            + "\n".join(table_rows)
            + "\n\n"
            + _generate_toctree(doc_entries, maxdepth=1)
            + "\n"
        )
        _write_text(sections_dir / f"{stage_slug}.md", stage_md)

    curriculum_md = "# CUDA & AI Infra 94 天课程\n\n按 3 大篇章、14 个阶段自动汇总全部 `dayXX_*` 课程与深度专题：\n\n"
    for part in catalog_sync.PARTS:
        curriculum_md += f"## {part['name']} ({part['range']})\n\n{part['desc']}\n\n"
    curriculum_md += _generate_toctree(stage_entries, maxdepth=2) + "\n"
    _write_text(sections_dir / "curriculum.md", curriculum_md)

    # 4. QingTian 算力平台目录页
    qt_md = "# QingTian 算力调度平台\n\n收录 `QingTian/` 目录下的系统架构说明、设计规划与优化执行文档：\n\n"
    qt_md += _generate_toctree([f"../{_docname(p)}" for p in info["qingtian"]], maxdepth=2) + "\n"
    _write_text(sections_dir / "qingtian.md", qt_md)

    # 5. Speed-Demon 三部曲目录页
    sd_sub_entries: list[str] = []
    for sd in info["speedDemon"]:
        sd_slug = f"speed_demon_{sd['id']}"
        sd_sub_entries.append(sd_slug)
        entries = [f"../{_docname(p)}" for p in sd["topMds"]]
        for ch in sd["chapters"]:
            entries.extend(f"../{_docname(p)}" for p in ch["mds"])
        sd_page = (
            f"# {sd['title']} — {sd['subtitle']}\n\n"
            f"> {sd['desc']}\n\n"
            + _generate_toctree(entries, maxdepth=2)
            + "\n"
        )
        _write_text(sections_dir / f"{sd_slug}.md", sd_page)

    sd_index = "# Speed-Demon 性能三部曲\n\n覆盖 CUDA / Python / Go 三大技术栈的系统化性能分析、反模式库与排障决策树：\n\n"
    sd_index += _generate_toctree(sd_sub_entries, maxdepth=2) + "\n"
    _write_text(sections_dir / "speed_demon.md", sd_index)

    # 6. 公共工具与算子库
    common_md = "# 公共工具与高频算子库\n\n" + _generate_toctree([f"../{_docname(p)}" for p in info["commonDocs"]], maxdepth=2) + "\n"
    _write_text(sections_dir / "common.md", common_md)

    # 7. 合规与依赖清单
    comp_md = "# 依赖清单与开源合规\n\n收录 `docs/compliance/` 下的开源许可证盘点与安全审计报告：\n\n"
    comp_md += _generate_toctree([f"../{_docname(p)}" for p in info["compliance"]], maxdepth=2) + "\n"
    _write_text(sections_dir / "compliance.md", comp_md)


def cmd_prepare() -> int:
    """清空并生成 Sphinx 构建源树 docs/readthedocs/build/src。"""
    if BUILD_SRC.exists():
        shutil.rmtree(BUILD_SRC)
    BUILD_SRC.mkdir(parents=True, exist_ok=True)

    info = discover_repo_docs()
    all_warnings: list[str] = []

    # 复制并预处理全部 Markdown 文档，保持原仓库目录层级以保留交叉相对路径
    for md_path in info["allMdPaths"]:
        rel = md_path.relative_to(REPO_ROOT)
        raw_text = catalog_sync.read_text(md_path)
        rewritten, warns = rewrite_markdown_links(raw_text, md_path, info["includedMds"])
        all_warnings.extend(warns)
        _write_text(BUILD_SRC / rel, rewritten)

    # 复制全部图片资产（SVG/PNG 等），供 Sphinx 直接打包到 HTML 输出中
    for img_path in info["images"]:
        rel = img_path.relative_to(REPO_ROOT)
        dst = BUILD_SRC / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(img_path, dst)

    generate_index_pages(info)

    print(
        f"[OK] Prepared Sphinx source tree in {BUILD_SRC.relative_to(REPO_ROOT)} — "
        f"{len(info['allMdPaths'])} markdown files, {len(info['days'])} days, "
        f"{len(info['images'])} images, {len(info['slides'])} slides."
    )
    if all_warnings:
        print(f"[WARN] Link rewrite fallback notices ({len(all_warnings)}):")
        for w in all_warnings:
            print(f"  - {w}")
    return 0


def _patch_portal_copy(portal_dir: Path) -> None:
    """
    仅对发布输出目录中的 docs/index.html 与 docs/assets/app.js 副本做在线站点适配：
    1. 将原先直连 .md 文件的链接改写为 Sphinx 生成的 .html 页面；
    2. 在门户顶栏追加返回 Sphinx 文档首页的入口链接；
    原始仓库 docs/ 文件保持一字节不改，避免破坏本地 file:// 离线门户与校验脚本。
    """
    app_js = portal_dir / "assets" / "app.js"
    if app_js.is_file():
        js = app_js.read_text(encoding="utf-8")
        # 固定写死的 Markdown 跳转按钮改指向 Sphinx 渲染后的 .html
        fixed_replacements = [
            ('../QingTian/README.md"', '../QingTian/README.html"'),
            ('../${esc(d.path)}"', '../${esc(d.path.replace(/\\.md$/i, \'.html\'))}"'),
            ('../${esc(active.readme)}"', '../${esc(active.readme.replace(/\\.md$/i, \'.html\'))}"'),
            ('./guides/COMMON_PITFALLS.md"', './guides/COMMON_PITFALLS.html"'),
            ('./guides/CHEATSHEET.md"', './guides/CHEATSHEET.html"'),
            ('./guides/STAGE_CHECKLISTS.md"', './guides/STAGE_CHECKLISTS.html"'),
        ]
        for old, new in fixed_replacements:
            js = js.replace(old, new)

        # 离线阅读器渲染 Markdown 正文内的相对链接时，.md → .html，源码文件 → GitHub blob
        old_fallback = "return `<a href=\"../${esc(resolved)}\" target=\"_blank\">${label}</a>`;"
        new_fallback = (
            "if (/\\.md(#.*)?$/i.test(resolved)) {\n"
            "        return `<a href=\"../${esc(resolved.replace(/\\.md(#|$)/i, '.html$1'))}\" target=\"_blank\">${label}</a>`;\n"
            "      }\n"
            f"      return `<a href=\"{GITHUB_REPO_URL}/blob/{GITHUB_BRANCH}/${{esc(resolved)}}\" target=\"_blank\" rel=\"noopener noreferrer\">${{label}}</a>`;"
        )
        if old_fallback in js:
            js = js.replace(old_fallback, new_fallback)
        app_js.write_text(js, encoding="utf-8")

    index_html = portal_dir / "index.html"
    if index_html.is_file():
        html = index_html.read_text(encoding="utf-8")
        marker = '<div class="topbar-right">'
        back_link = (
            '<div class="topbar-right">\n'
            '          <a class="btn" href="../index.html" title="返回 Read the Docs 文档站首页">← 文档站</a>'
        )
        if marker in html and "../index.html" not in html:
            html = html.replace(marker, back_link, 1)
            index_html.write_text(html, encoding="utf-8")


def verify_html_output(html_dir: Path, info: dict[str, Any]) -> None:
    """校验构建输出：核心入口、全部 Day 页面、交互式 Slides 与本地链接必须完整有效。"""
    errors: list[str] = []

    required = [
        html_dir / "index.html",
        html_dir / "README.html",
        html_dir / "docs" / "index.html",
        html_dir / "docs" / "data" / "catalog.js",
        html_dir / "docs" / "data" / "guides_bundle.js",
        html_dir / "docs" / "assets" / "slides-kit" / "slides.css",
        html_dir / "docs" / "assets" / "slides-kit" / "slides.js",
    ]
    for p in required:
        if not p.is_file():
            errors.append(f"缺少核心输出文件: {p.relative_to(html_dir).as_posix()}")

    for md_path in info["allMdPaths"]:
        html_path = html_dir / md_path.relative_to(REPO_ROOT).with_suffix(".html")
        if not html_path.is_file():
            errors.append(f"缺少渲染后的文档页: {html_path.relative_to(html_dir).as_posix()}")

    for slide_path in info["slides"]:
        dst_slide = html_dir / slide_path.relative_to(REPO_ROOT)
        if not dst_slide.is_file():
            errors.append(f"缺少交互式幻灯片: {dst_slide.relative_to(html_dir).as_posix()}")

    # 抽检构建后的站内相对引用（_images / _slides.html / docs/index.html）确保零断链
    href_re = re.compile(r'(?:href|src)="([^"]+)"')
    check_pages = [
        html_dir / "index.html",
        *[html_dir / p.relative_to(REPO_ROOT).with_suffix(".html") for p in info["guides"]],
        *[html_dir / d["readme"].relative_to(REPO_ROOT).with_suffix(".html") for d in info["days"] if d["readme"]],
    ]
    for page in check_pages:
        if not page.is_file():
            continue
        content = page.read_text(encoding="utf-8", errors="replace")
        for ref in href_re.findall(content):
            if re.match(r"^(https?:|mailto:|data:|javascript:|#)", ref, flags=re.IGNORECASE):
                continue
            clean_ref = urllib.parse.unquote(ref.split("#")[0].split("?")[0])
            if not clean_ref:
                continue
            if not (clean_ref.endswith((".svg", ".png", "_slides.html")) or clean_ref.endswith("docs/index.html")):
                continue
            target = (page.parent / clean_ref).resolve()
            if not target.exists():
                errors.append(f"HTML 断链 {page.relative_to(html_dir).as_posix()} -> {ref}")

    if errors:
        for err in errors[:30]:
            print(f"[FAIL] {err}", file=sys.stderr)
        raise RuntimeError(f"产物校验失败，共发现 {len(errors)} 处问题")


def cmd_publish(html_dir: Path) -> int:
    """将原交互门户与全仓交互式 Slides / SVG 同步到输出目录，并运行完整性校验。"""
    if not html_dir.is_dir():
        raise FileNotFoundError(f"HTML 输出目录不存在: {html_dir}")

    info = discover_repo_docs()
    portal_out = html_dir / "docs"
    portal_out.mkdir(parents=True, exist_ok=True)

    # 1. 复制离线门户核心入口与静态资产（assets / data），不覆盖 Sphinx 刚生成的 guides/compliance html
    shutil.copy2(REPO_ROOT / "docs" / "index.html", portal_out / "index.html")
    for sub in ("assets", "data"):
        src_sub = REPO_ROOT / "docs" / sub
        dst_sub = portal_out / sub
        if dst_sub.exists():
            shutil.rmtree(dst_sub)
        shutil.copytree(src_sub, dst_sub)

    _patch_portal_copy(portal_out)

    # 2. 复制交互式 Slides HTML 与全部原始图片路径（供 docs/index.html 门户与章节直链复用）
    for asset_path in [*info["slides"], *info["images"]]:
        rel = asset_path.relative_to(REPO_ROOT)
        dst = html_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(asset_path, dst)

    # 3. 校验全部页面与资源零断链
    verify_html_output(html_dir, info)

    print(
        f"[OK] Published portal & assets into {html_dir} — "
        f"{len(info['allMdPaths'])} HTML docs, {len(info['slides'])} slides, {len(info['images'])} images verified."
    )
    return 0


def cmd_build(html_dir: Path) -> int:
    """本地一键全流程：检查/同步 catalog → prepare → sphinx-build → publish。"""
    check_res = subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "sync_docs_catalog.py"), "--check"], cwd=REPO_ROOT)
    if check_res.returncode != 0:
        subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "sync_docs_catalog.py")], cwd=REPO_ROOT, check=True)
    cmd_prepare()

    sphinx_bin = shutil.which("sphinx-build")
    if not sphinx_bin:
        venv_sphinx = Path(sys.executable).parent / "sphinx-build"
        if venv_sphinx.is_file():
            sphinx_bin = str(venv_sphinx)
    if not sphinx_bin:
        raise RuntimeError("未找到 sphinx-build，请先安装 docs/readthedocs/requirements.txt")

    html_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            sphinx_bin,
            "-j",
            "auto",
            "-T",
            "-b",
            "html",
            "-d",
            str(BUILD_DOCTREES),
            "-c",
            str(RTD_DIR),
            str(BUILD_SRC),
            str(html_dir),
        ],
        cwd=REPO_ROOT,
        check=True,
    )
    return cmd_publish(html_dir)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build and verify Read the Docs site for cuda_learning.")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("prepare", help="Scan repo docs and generate Sphinx source tree.")

    pub_p = sub.add_parser("publish", help="Copy interactive portal/slides into Sphinx HTML output and verify.")
    pub_p.add_argument("--html", type=Path, required=True, help="Sphinx HTML output directory.")

    build_p = sub.add_parser("build", help="Run full local build (sync + prepare + sphinx-build + publish).")
    build_p.add_argument("--html", type=Path, default=DEFAULT_HTML_OUT, help="Sphinx HTML output directory.")

    args = parser.parse_args()
    if args.command == "prepare":
        return cmd_prepare()
    if args.command == "publish":
        return cmd_publish(args.html.resolve())
    if args.command == "build":
        return cmd_build(args.html.resolve())
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

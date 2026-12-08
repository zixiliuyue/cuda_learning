"""CUDA & AI Infra 工程知识库 Read the Docs (Sphinx) 站点配置。

构建源树（``build/src``）由 ``build_docs.py prepare`` 从原仓库 Markdown 与图表自动生成，
因此原始文档目录保持唯一事实源；本文件仅负责主题、扩展、排版与数学/图表渲染配置。
"""
from __future__ import annotations

project = "CUDA & AI Infra 工程知识库"
author = "zixiliuyue"
copyright = "2026, zixiliuyue"
language = "zh_CN"

# 启用 MyST Markdown 解析、MathJax 公式渲染与 Mermaid 流程图支持
extensions = [
    "myst_parser",
    "sphinx.ext.mathjax",
    "sphinxcontrib.mermaid",
]

source_suffix = {".md": "markdown"}
root_doc = "index"

# 排除构建中间目录与静态/模板辅助目录，避免 Sphinx 将其当作文档源文件扫描
exclude_patterns = ["_build", "build", "_static", "_templates"]

# 启用常用 Markdown 扩展（不含 linkify，避免引入额外运行时依赖）
myst_enable_extensions = [
    "amsmath",
    "attrs_block",
    "attrs_inline",
    "colon_fence",
    "deflist",
    "dollarmath",
    "html_image",
    "substitution",
    "tasklist",
]

# 将 ```mermaid 代码块自动转为 mermaid 指令由 sphinxcontrib-mermaid 渲染
myst_fence_as_directive = ["mermaid"]
myst_heading_anchors = 3
myst_dmath_allow_labels = True

# 保留图片原生图注而不强制编号，兼容各天独立文档的排版风格
numfig = False

html_theme = "sphinx_rtd_theme"
# 区分页面主标题与站点后缀，避免首页标题出现重复拼接
html_title = "在线文档站"
html_favicon = "_static/favicon.svg"
html_show_sourcelink = False
html_static_path = ["_static"]
templates_path = ["_templates"]
html_css_files = ["custom.css"]
html_js_files = ["custom.js"]
html_last_updated_fmt = "%Y-%m-%d"

html_theme_options = {
    "navigation_depth": 3,
    # 折叠非当前激活分组，避免 300+ 文档页面各自重复渲染全量侧边栏导致体积膨胀和构建缓慢
    "collapse_navigation": True,
    "titles_only": False,
    "sticky_navigation": True,
    "prev_next_buttons_location": "both",
}

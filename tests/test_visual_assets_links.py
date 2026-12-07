"""校验全仓图文资产（交互式 Slides HTML、SVG 架构图、Markdown 引用与门户同步脚本）的完整性。"""

import pathlib
import re
import subprocess
import sys
import unittest
import xml.etree.ElementTree as ET


ROOT = pathlib.Path(__file__).resolve().parents[1]


class TestVisualAssetsAndLinks(unittest.TestCase):
    """确保所有幻灯片、SVG 架构图及文档相对引用路径真实存在且结构合法。"""

    def test_svg_diagrams_are_valid_xml(self):
        """所有 dayXX_*/assets/*.svg 必须能被标准 XML 解析器无错解析。"""
        svgs = sorted(ROOT.glob("day*/assets/*.svg"))
        self.assertGreaterEqual(len(svgs), 10, "应至少包含 10 张课程架构图 SVG")
        for svg in svgs:
            with self.subTest(svg=svg.relative_to(ROOT).as_posix()):
                tree = ET.parse(svg)
                self.assertTrue(tree.getroot().tag.endswith("svg"))

    def test_slides_html_reference_existing_kit_and_sections(self):
        """所有 *_slides.html 必须包含有效的幻灯片页且引用的 slides-kit 资源真实存在。"""
        slides = sorted(list(ROOT.glob("day*/*_slides.html")) + list(ROOT.glob("day*/assets/*_slides.html")))
        self.assertGreaterEqual(len(slides), 15, "应至少包含 15 套交互式幻灯片")
        for html_path in slides:
            with self.subTest(slide=html_path.relative_to(ROOT).as_posix()):
                text = html_path.read_text(encoding="utf-8")
                sections = re.findall(r'<section[^>]*class=["\'][^"\']*\bslide\b[^"\']*["\'][^>]*data-title=["\']([^"\']+)["\']', text)
                self.assertGreaterEqual(len(sections), 3, f"{html_path.name} 至少应包含 3 页幻灯片")

                # 校验引用的本地 css/js 资产相对路径真实存在，避免移动目录后断链
                for ref in re.findall(r'(?:href|src)=["\']([^"\']*slides-kit/[^"\']+)["\']', text):
                    resolved = (html_path.parent / ref.split("?")[0].split("#")[0]).resolve()
                    self.assertTrue(resolved.is_file(), f"{html_path.name} 引用不存在的底座文件: {ref}")

    def test_markdown_visual_links_have_no_broken_targets(self):
        """检查 README.md、docs/guides/*.md 与各 dayXX/README.md 中的 SVG 与 Slides 链接无断链。"""
        md_files = [
            ROOT / "README.md",
            *sorted((ROOT / "docs" / "guides").glob("*.md")),
            *sorted(ROOT.glob("day*/README.md")),
        ]
        link_pat = re.compile(r'!?\[[^\]]*\]\(([^)\s]+)\)')
        checked_count = 0
        for md in md_files:
            text = md.read_text(encoding="utf-8")
            # 跳过围栏代码块，避免把示例命令里的括号误判为链接
            clean = re.sub(r"```[\s\S]*?```", "", text)
            for match in link_pat.finditer(clean):
                target = match.group(1)
                if re.match(r"^(https?:|mailto:|#)", target, re.IGNORECASE):
                    continue
                if not re.search(r"(\.svg|\.png|_slides\.html)(#.*)?$", target, re.IGNORECASE):
                    continue
                checked_count += 1
                rel_only = target.split("#")[0].split("?")[0]
                resolved = (md.parent / rel_only).resolve()
                with self.subTest(md=md.relative_to(ROOT).as_posix(), target=target):
                    self.assertTrue(resolved.is_file(), f"Markdown 断链: {md.relative_to(ROOT)} -> {target}")
        self.assertGreater(checked_count, 35, "应覆盖全部指南与每日文档中的图解链接")

    def test_sync_docs_catalog_check_passes(self):
        """校验 docs/data/catalog.js 与 guides_bundle.js 与仓库源码完全同步。"""
        script = ROOT / "scripts" / "sync_docs_catalog.py"
        res = subprocess.run([sys.executable, str(script), "--check"], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, msg=f"sync_docs_catalog --check 失败:\n{res.stdout}\n{res.stderr}")


if __name__ == "__main__":
    unittest.main()

"""校验 Read the Docs 配置、全仓文档自动扫描、链接改写与产物生成逻辑。"""

from __future__ import annotations

import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
RTD_DIR = ROOT / "docs" / "readthedocs"
if str(RTD_DIR) not in sys.path:
    sys.path.insert(0, str(RTD_DIR))

import build_docs  # noqa: E402


class TestReadTheDocsBuild(unittest.TestCase):
    """覆盖 .readthedocs.yaml、自动扫描、链接改写与冗余分割线清理。"""

    def test_rtd_config_files_exist_and_reference_valid_paths(self):
        """根目录 .readthedocs.yaml 与 docs/readthedocs 核心配置文件必须齐备且语法正确。"""
        rtd_yaml = (ROOT / ".readthedocs.yaml").read_text(encoding="utf-8")
        self.assertIn("version: 2", rtd_yaml)
        self.assertIn("docs/readthedocs/requirements.txt", rtd_yaml)
        self.assertIn("docs/readthedocs/conf.py", rtd_yaml)
        self.assertIn("docs/readthedocs/build_docs.py prepare", rtd_yaml)
        self.assertIn("docs/readthedocs/build_docs.py publish", rtd_yaml)
        self.assertTrue((RTD_DIR / "conf.py").is_file())
        self.assertTrue((RTD_DIR / "requirements.txt").is_file())

    def test_discover_repo_docs_covers_all_sections(self):
        """自动扫描应覆盖 guides、compliance、94 天课程、QingTian 与 Speed-Demon 三部曲。"""
        info = build_docs.discover_repo_docs()
        self.assertGreaterEqual(len(info["days"]), 94)
        self.assertGreaterEqual(len(info["guides"]), 5)
        self.assertGreaterEqual(len(info["compliance"]), 2)
        self.assertGreaterEqual(len(info["qingtian"]), 6)
        self.assertEqual(len(info["speedDemon"]), 3)
        self.assertGreaterEqual(len(info["slides"]), 16)
        self.assertGreaterEqual(len(info["images"]), 10)
        self.assertIn("docs/guides/CHEATSHEET.md", info["includedMds"])
        self.assertIn("common/cuda_kernels/README.md", info["includedMds"])

    def test_rewrite_markdown_links_preserves_code_and_rewrites_sources(self):
        """链接改写应保护行内代码/代码块，并正确转换 Windows file:// 与源码链接。"""
        src_md = ROOT / "day18_graph_bfs" / "README.md"
        included = {"day18_graph_bfs/README.md", "day24_tensorrt/README.md", "docs/guides/CHEATSHEET.md"}
        sample = (
            "行内示例 `val(4B)+col(4B)` 与 `kernel[grid](...)` 不应被改写。\n\n"
            "```cpp\n"
            "// [fake](src/not_a_link.cu)\n"
            "```\n\n"
            "- [源码](src/main.cu)\n"
            "- [行号](file:///f:/code/cuda_learning/day18_graph_bfs/src/main.cu#L10-L20)\n"
            "- [目录](../day24_tensorrt/)\n"
            "- [速查](../docs/guides/CHEATSHEET.md)\n"
            "- [缺失](../day_not_exist/)\n"
        )
        out, warnings = build_docs.rewrite_markdown_links(sample, src_md, included)
        self.assertIn("`val(4B)+col(4B)`", out)
        self.assertIn("`kernel[grid](...)`", out)
        self.assertIn("// [fake](src/not_a_link.cu)", out)
        self.assertIn(f"[源码]({build_docs.GITHUB_REPO_URL}/blob/main/day18_graph_bfs/src/main.cu)", out)
        self.assertIn(f"[行号]({build_docs.GITHUB_REPO_URL}/blob/main/day18_graph_bfs/src/main.cu#L10-L20)", out)
        self.assertIn("[目录](../day24_tensorrt/README.md)", out)
        self.assertIn("[速查](../docs/guides/CHEATSHEET.md)", out)
        self.assertEqual(len(warnings), 1)
        self.assertNotIn("day_not_exist", out)

    def test_sanitize_docutils_transitions_removes_invalid_rules(self):
        """章节开头、连续与文档结尾的冗余 --- 应被清理，Setext 标题下划线不受影响。"""
        raw = (
            "# 标题\n\n"
            "---\n\n"
            "## 小节\n\n"
            "---\n\n"
            "正文段落\n\n"
            "---\n\n"
            "---\n\n"
            "Setext 标题\n"
            "---\n\n"
            "结尾段落\n\n"
            "---\n"
        )
        cleaned = build_docs.sanitize_docutils_transitions(raw)
        self.assertIn("Setext 标题\n---", cleaned)
        # 保留 1 处合法分段横线与 1 处 Setext 标题下划线，共 2 处
        self.assertEqual(cleaned.count("\n---\n"), 2)
        self.assertNotIn("# 标题\n\n---", cleaned)
        self.assertNotIn("## 小节\n\n---", cleaned)
        self.assertFalse(cleaned.rstrip().endswith("---"))


if __name__ == "__main__":
    unittest.main()

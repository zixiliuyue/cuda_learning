# Read the Docs 在线文档站配置说明

本目录用于将 `cuda_learning` 仓库中的全部文档资产自动构建并发布到 **Read the Docs**，且不破坏原有 `docs/index.html` 的本地 `file://` 双击离线使用方式。

## 收录范围（自动扫描，无需手动维护目录）

每次提交推送后，`.readthedocs.yaml` 会自动触发：

1. `python scripts/sync_docs_catalog.py`：刷新 `docs/data/catalog.js` 与 `guides_bundle.js`；
2. `python docs/readthedocs/build_docs.py prepare`：动态扫描全仓文档并生成 Sphinx 源树（`docs/readthedocs/build/src`，不入库）：
   - 根目录总览 `README.md`
   - `docs/guides/`（学习大纲、14 阶段自检、API 速查、踩坑指南）与 `docs/compliance/`（依赖与合规报告）
   - `day01_*` ~ `day94_*`（含未来新增 `dayXX_*`）全部 `README.md`、`CUDA-*.md` 专题与 `assets/*.svg`
   - `QingTian/` 全部平台设计文档与 `common/cuda_kernels/README.md`
   - `Speed-Demon-Cuda/`、`Speed-Demon-Python/`、`Speed-Demon/` 全部调优与面试手册（含 Mermaid 渲染）
3. `sphinx-build`：使用 Sphinx + MyST + `sphinx-rtd-theme` + MathJax + Mermaid 构建静态 HTML；
4. `python docs/readthedocs/build_docs.py publish --html <out>`：同步原始交互门户（`docs/index.html`）及全仓交互式 `*_slides.html` 到输出目录并运行零断链校验。

## 本地预览

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r docs/readthedocs/requirements.txt
python docs/readthedocs/build_docs.py build
python -m http.server -d docs/readthedocs/build/html 8000
```

浏览器访问 `http://127.0.0.1:8000` 查看 Read the Docs 文档站，或访问 `http://127.0.0.1:8000/docs/index.html` 打开交互式全景门户。

## 启用自动更新（在 Read the Docs 平台绑定 GitHub）

1. 使用 GitHub 账号登录 Read the Docs（Community）；
2. 选择 **Import a Project** 并关联 `zixiliuyue/cuda_learning`；
3. 取一个唯一项目标识（slug，例如 `cuda-learning`），Read the Docs 会自动分配 `https://<slug>.readthedocs.io` 并在后续每次 `git push` 到 `main` 时通过 Webhook 自动重建发布。

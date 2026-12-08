#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
wsl2_5060ti_labs 周末实战专题单元测试。

覆盖：
  - 5 大子专题（含 GRPO / SpeechT5 TTS / SD1.5 / LLaMA-Factory 配置）文件完备性；
  - WSL2 /mnt/* 慢盘检测、JSONL 指标日志、OOM 调优建议与 eval_and_merge 16GB 安全参数；
  - 文本微调 SFT / DPO / GRPO 语料解析、规则奖励函数与 trl 签名兼容层；
  - FLUX _unpack_latents 像素维度保护、字符分词器、余弦学习率、Ubuntu 24.04 构建脚本语法；
  - 门户 catalog 扫描（scan_wsl2_labs）与 docs/index.html / app.js 接入检查；
  - 可选依赖（numpy / Pillow / torch）存在时验证合成 WAV、YOLO 标注、对比拼图及 MiniGPT 前反向。
"""

from __future__ import annotations

import importlib.util
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
LABS_DIR = ROOT / "wsl2_5060ti_labs"

for rel in (
    "",
    "01_llm_text_finetune",
    "02_image_gen_finetune",
    "03_scratch_nanogpt_cuda",
    "04_audio_whisper_lora",
    "05_cv_resnet_vit_yolo",
    "env",
):
    p = str((LABS_DIR / rel).resolve())
    if p not in sys.path:
        sys.path.insert(0, p)

if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import common_utils  # noqa: E402
import eval_and_merge  # noqa: E402
import infer_compare_grid  # noqa: E402
import llm_finetune_common as lfc  # noqa: E402
import run_all_smoke_tests  # noqa: E402
import sync_docs_catalog  # noqa: E402
import train_dpo  # noqa: E402
import train_grpo  # noqa: E402
import train_image_lora  # noqa: E402
import train_scratch  # noqa: E402
import train_sft_qlora  # noqa: E402
import train_tts_speecht5  # noqa: E402
import train_whisper_lora  # noqa: E402
import train_yolo_detect  # noqa: E402

HAS_PIL = importlib.util.find_spec("PIL") is not None
HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_TORCH = importlib.util.find_spec("torch") is not None


class TestWsl25060TiLabs(unittest.TestCase):
    """覆盖 Win10 WSL2 Ubuntu 24.04 + RTX 5060 Ti 16GB 专题的核心工程逻辑。"""

    def test_all_required_files_exist(self):
        """专题入口、环境脚本、LLaMA-Factory 模板与五大实战子专题文件均必须齐全。"""
        required = [
            "README.md",
            "common_utils.py",
            "run_all_smoke_tests.py",
            "env/setup_wsl2_ubuntu24.sh",
            "env/check_5060ti_env.py",
            "env/wslconfig.example",
            "env/requirements-core.txt",
            "env/requirements-llm.txt",
            "env/requirements-aigc.txt",
            "env/requirements-cv.txt",
            "01_llm_text_finetune/README.md",
            "01_llm_text_finetune/llm_finetune_common.py",
            "01_llm_text_finetune/train_sft_qlora.py",
            "01_llm_text_finetune/train_dpo.py",
            "01_llm_text_finetune/train_grpo.py",
            "01_llm_text_finetune/train_vlm_text_qlora.py",
            "01_llm_text_finetune/eval_and_merge.py",
            "01_llm_text_finetune/data/sample_alpaca_zh.jsonl",
            "01_llm_text_finetune/data/sample_dpo_zh.jsonl",
            "01_llm_text_finetune/data/sample_grpo_zh.jsonl",
            "01_llm_text_finetune/llamafactory/README.md",
            "01_llm_text_finetune/llamafactory/dataset_info.json",
            "01_llm_text_finetune/llamafactory/qwen25_7b_qlora_sft.yaml",
            "01_llm_text_finetune/llamafactory/qwen25_7b_qlora_dpo.yaml",
            "02_image_gen_finetune/README.md",
            "02_image_gen_finetune/train_image_lora.py",
            "02_image_gen_finetune/infer_compare_grid.py",
            "03_scratch_nanogpt_cuda/README.md",
            "03_scratch_nanogpt_cuda/model_gpt.py",
            "03_scratch_nanogpt_cuda/train_scratch.py",
            "03_scratch_nanogpt_cuda/triton_fused_ops.py",
            "03_scratch_nanogpt_cuda/data/sample_corpus.txt",
            "04_audio_whisper_lora/README.md",
            "04_audio_whisper_lora/train_whisper_lora.py",
            "04_audio_whisper_lora/train_tts_speecht5.py",
            "05_cv_resnet_vit_yolo/README.md",
            "05_cv_resnet_vit_yolo/train_cls_resnet_vit.py",
            "05_cv_resnet_vit_yolo/train_yolo_detect.py",
        ]
        for rel in required:
            with self.subTest(file=rel):
                self.assertTrue((LABS_DIR / rel).is_file(), f"缺少专题文件: {rel}")

    def test_windows_drvfs_path_detection(self):
        """WSL2 /mnt/<盘符>/ 路径应触发慢盘识别，Linux 原生路径与 /mnt/wsl 不误报。"""
        self.assertTrue(common_utils.is_windows_drvfs_path("/mnt/c/Users/test/dataset"))
        self.assertTrue(common_utils.is_windows_drvfs_path("/mnt/f/code/cuda_learning"))
        self.assertFalse(common_utils.is_windows_drvfs_path("/home/ubuntu/datasets"))
        self.assertFalse(common_utils.is_windows_drvfs_path("/mnt/wsl/docker-desktop"))

    def test_metrics_logger_and_oom_advice(self):
        """MetricsLogger 应写出合法 JSONL 行，OOM 建议应包含显存调优关键步骤。"""
        with tempfile.TemporaryDirectory() as tmp:
            log_file = pathlib.Path(tmp) / "sub" / "metrics.jsonl"
            logger = common_utils.MetricsLogger(log_file)
            logger.log(1, {"loss": 1.2345})
            logger.log(2, {"loss": 0.9876})
            lines = log_file.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 2)
            first = json.loads(lines[0])
            self.assertEqual(first["step"], 1)
            self.assertEqual(first["loss"], 1.2345)
            self.assertIn("peak_allocated_mb", first)

        advice = common_utils.format_oom_advice("单元测试")
        self.assertIn("gradient_checkpointing", advice)
        self.assertIn("batch size", advice)

    def test_sft_dpo_and_grpo_sample_datasets_and_rewards(self):
        """内置 SFT / DPO / GRPO 中文语料与规则奖励函数应全部精确有效。"""
        sft_records = train_sft_qlora.load_jsonl_records(LABS_DIR / "01_llm_text_finetune" / "data" / "sample_alpaca_zh.jsonl")
        self.assertGreaterEqual(len(sft_records), 20)

        dpo_records = train_dpo.load_dpo_records(LABS_DIR / "01_llm_text_finetune" / "data" / "sample_dpo_zh.jsonl")
        self.assertGreaterEqual(len(dpo_records), 10)

        grpo_records = train_grpo.load_grpo_records(LABS_DIR / "01_llm_text_finetune" / "data" / "sample_grpo_zh.jsonl")
        self.assertGreaterEqual(len(grpo_records), 10)

        # 验证 GRPO 格式与准确率奖励函数（兼顾纯文本与对话列表格式）
        good_comp = "<think>7B * 0.5B = 3.5GB</think><answer>3.5</answer>"
        partial_comp = [{"role": "assistant", "content": "<answer>3.5</answer>"}]
        bad_comp = "随便猜一个 99"
        fmt_scores = train_grpo.format_reward_func([good_comp, partial_comp, bad_comp])
        self.assertEqual(fmt_scores, [1.0, 0.5, 0.0])
        acc_scores = train_grpo.accuracy_reward_func([good_comp, partial_comp, bad_comp], expected=["3.5", "3.5", "3.5"])
        self.assertEqual(acc_scores, [1.0, 1.0, 0.0])

    def test_eval_merge_safety_flags_and_llamafactory_dataset_info(self):
        """验证 eval_and_merge 安全参数解析与 LLaMA-Factory dataset_info.json 映射完整性。"""
        args = eval_and_merge.parse_args(["--eval-4bit", "--merge-device", "cpu", "--merge-dir", "/tmp/m"])
        self.assertTrue(args.eval_4bit)
        self.assertEqual(args.merge_device, "cpu")
        self.assertEqual(args.merge_dir, "/tmp/m")

        lf_dir = LABS_DIR / "01_llm_text_finetune" / "llamafactory"
        ds_info = json.loads((lf_dir / "dataset_info.json").read_text(encoding="utf-8"))
        for ds_name in ("cuda_sft_zh", "cuda_dpo_zh"):
            self.assertIn(ds_name, ds_info)
            rel_file = (lf_dir / ds_info[ds_name]["file_name"]).resolve()
            self.assertTrue(rel_file.is_file(), f"LLaMA-Factory 数据路径不存在: {rel_file}")

    def test_image_lora_modes_and_flux_unpack_no_half_bug(self):
        """验证 SD1.5 / FLUX schnell CLI 解析且 FluxPipeline._unpack_latents 不存在 // 2 截断缺陷。"""
        sd15_args = train_image_lora.parse_args(["--mode", "sd15", "--sample-every", "50"])
        self.assertEqual(sd15_args.mode, "sd15")
        self.assertEqual(sd15_args.sample_every, 50)

        flux_args = train_image_lora.parse_args(["--mode", "flux", "--flux-variant", "schnell"])
        self.assertEqual(flux_args.flux_variant, "schnell")

        src = (LABS_DIR / "02_image_gen_finetune" / "train_image_lora.py").read_text(encoding="utf-8")
        self.assertIn("FluxPipeline._unpack_latents(pred, h * vae_scale_factor, w * vae_scale_factor, vae_scale_factor)", src)
        self.assertNotIn("h * vae_scale_factor // 2", src)

    def test_sft_mode_cli_and_pad_token_helper(self):
        """验证 full_sft / lora / qlora 参数解析与 pad_token 兜底设置。"""
        ns_full = train_sft_qlora.parse_args(["--mode", "full_sft", "--smoke-test"])
        self.assertEqual(ns_full.mode, "full_sft")
        self.assertTrue(ns_full.smoke_test)

        class DummyTok:
            pad_token = None
            eos_token = "</s>"

        tok = DummyTok()
        lfc.set_pad_token_if_missing(tok)
        self.assertEqual(tok.pad_token, "</s>")

    def test_trl_version_compat_layer_for_sft_and_dpo(self):
        """验证 SFT 与 DPO/GRPO 共用的 trl 签名兼容层能同时适配新旧参数命名。"""

        class NewConfig:
            def __init__(self, output_dir, max_length=512, beta=0.1, dataset_text_field="text"):
                self.output_dir = output_dir
                self.max_length = max_length
                self.beta = beta
                self.dataset_text_field = dataset_text_field

        class OldConfig:
            def __init__(self, output_dir, max_seq_length=512):
                self.output_dir = output_dir
                self.max_seq_length = max_seq_length

        class NewTrainer:
            def __init__(self, model, args, train_dataset, peft_config=None, processing_class=None):
                self.processing_class = processing_class
                self.args = args

        class OldDPOTrainer:
            def __init__(self, model, args, train_dataset, tokenizer=None, beta=0.1, max_length=512):
                self.tokenizer = tokenizer
                self.beta = beta
                self.max_length = max_length

        cfg_new = train_sft_qlora.build_sft_config_compat(NewConfig, {"output_dir": "out", "max_seq_length": 1024, "dataset_text_field": "text"})
        self.assertEqual(cfg_new.max_length, 1024)

        cfg_old = lfc.build_trainer_config_compat(OldConfig, {"output_dir": "out", "max_length": 768})
        self.assertEqual(cfg_old.max_seq_length, 768)

        tr_new = train_sft_qlora.build_sft_trainer_compat(NewTrainer, "m", cfg_new, "ds", "peft", "tok", 1024)
        self.assertEqual(tr_new.processing_class, "tok")

        tr_old_dpo = lfc.build_trainer_compat(
            OldDPOTrainer,
            model="m",
            args=cfg_old,
            train_dataset="ds",
            peft_config="peft",
            tokenizer="tok",
            extra_legacy_kwargs={"beta": 0.2, "max_length": 512},
        )
        self.assertEqual(tr_old_dpo.tokenizer, "tok")
        self.assertEqual(tr_old_dpo.beta, 0.2)

    def test_char_tokenizer_and_cosine_lr(self):
        """字符分词器应可逆编解码，余弦学习率应满足预热与单调衰减特性。"""
        corpus = (LABS_DIR / "03_scratch_nanogpt_cuda" / "data" / "sample_corpus.txt").read_text(encoding="utf-8")
        tok = train_scratch.CharTokenizer(corpus)
        sample = "Blackwell sm_120 与 RoPE"
        self.assertEqual(tok.decode(tok.encode(sample)), sample)

        lr0 = train_scratch.get_cosine_lr(0, total_steps=100, warmup_steps=10, max_lr=1e-3, min_lr=1e-4)
        lr_peak = train_scratch.get_cosine_lr(10, total_steps=100, warmup_steps=10, max_lr=1e-3, min_lr=1e-4)
        lr_end = train_scratch.get_cosine_lr(100, total_steps=100, warmup_steps=10, max_lr=1e-3, min_lr=1e-4)
        self.assertLess(lr0, lr_peak)
        self.assertAlmostEqual(lr_peak, 1e-3, places=6)
        self.assertAlmostEqual(lr_end, 1e-4, places=6)

    def test_tts_ascii_encode_and_portal_integration(self):
        """验证 SpeechT5 文本编码结尾 EOS 标记以及 docs/index.html 门户整合完整性。"""
        ids = train_tts_speecht5.simple_ascii_encode("hello")
        self.assertEqual(ids[-1], 1)

        labs_cat = sync_docs_catalog.scan_wsl2_labs()
        self.assertEqual(len(labs_cat["topics"]), 5)
        index_html = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")
        app_js = (ROOT / "docs" / "assets" / "app.js").read_text(encoding="utf-8")
        self.assertIn('data-view="labs"', index_html)
        self.assertIn("renderWsl2Labs", app_js)

    def test_setup_script_bash_syntax_and_dry_run(self):
        """setup_wsl2_ubuntu24.sh 应通过 bash -n 语法检查且 --dry-run 正常退出。"""
        bash = shutil.which("bash")
        if not bash:
            self.skipTest("当前环境缺少 bash")
        script = LABS_DIR / "env" / "setup_wsl2_ubuntu24.sh"
        syntax_res = subprocess.run([bash, "-n", str(script)], capture_output=True, text=True)
        self.assertEqual(syntax_res.returncode, 0, msg=syntax_res.stderr)

        with tempfile.TemporaryDirectory() as tmp:
            dry_res = subprocess.run(
                [bash, str(script), "--profile", "all", "--skip-apt", "--dry-run", "--venv-dir", str(pathlib.Path(tmp) / "venv")],
                capture_output=True,
                text=True,
            )
            self.assertEqual(dry_res.returncode, 0, msg=dry_res.stderr)
            self.assertIn("cu128", dry_res.stdout)
            self.assertIn("DRY-RUN", dry_res.stdout)

    def test_run_all_smoke_tasks_covers_five_tracks(self):
        """一键冒烟调度器应覆盖 1~5 五大专题（含 GRPO 与 SpeechT5）并支持 --help。"""
        tasks = run_all_smoke_tests.build_smoke_tasks(sys.executable)
        track_ids = {t.track_id for t in tasks}
        self.assertEqual(track_ids, {"1", "2", "3", "4", "5"})
        cmd_strs = " ".join(" ".join(t.cmd) for t in tasks)
        self.assertIn("train_grpo.py", cmd_strs)
        self.assertIn("train_tts_speecht5.py", cmd_strs)
        help_res = subprocess.run([sys.executable, str(LABS_DIR / "run_all_smoke_tests.py"), "--help"], capture_output=True, text=True)
        self.assertEqual(help_res.returncode, 0)

    @unittest.skipUnless(HAS_NUMPY, "需要 numpy 验证合成 WAV 生成与读取")
    def test_synthetic_wav_roundtrip(self):
        """标准库 wave 合成与 read_wav_16k 读取应能在无第三方音频后端下正常工作。"""
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = pathlib.Path(tmp) / "tone.wav"
            train_whisper_lora.write_synthetic_wav(wav_path, freq_hz=440.0, duration_sec=0.5, sr=16000)
            audio, sr = train_whisper_lora.read_wav_16k(wav_path)
            self.assertEqual(sr, 16000)
            self.assertEqual(len(audio), 8000)

    @unittest.skipUnless(HAS_PIL, "需要 Pillow 验证生图集、对比拼图与 YOLO 标签生成器")
    def test_image_generators_and_compare_grid(self):
        """生成的数据集图片、左右对比网格与 YOLO 归一化标注坐标必须合法。"""
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = pathlib.Path(tmp)
            img_dir = train_image_lora.prepare_demo_image_dataset(tmp_dir / "diff_demo", size=128, count=3)
            self.assertEqual(len(list(img_dir.glob("*.png"))), 3)
            self.assertEqual(len(list(img_dir.glob("*.txt"))), 3)

            left = Image.new("RGB", (64, 64), (200, 40, 40))
            right = Image.new("RGB", (64, 64), (40, 180, 90))
            grid = infer_compare_grid.compose_side_by_side_grid(left, right)
            self.assertEqual(grid.size, (64 * 2 + 12, 64 + 36))

            yaml_path = train_yolo_detect.generate_synthetic_yolo_dataset(tmp_dir / "yolo_demo", num_train=4, num_val=2, img_size=160)
            self.assertTrue(yaml_path.is_file())
            lbl_files = list((tmp_dir / "yolo_demo" / "labels" / "train").glob("*.txt"))
            self.assertEqual(len(lbl_files), 4)
            for lbl in lbl_files:
                for line in lbl.read_text(encoding="utf-8").strip().splitlines():
                    cls_id, cx, cy, w, h = line.split()
                    self.assertIn(int(cls_id), (0, 1, 2))
                    for val in (float(cx), float(cy), float(w), float(h)):
                        self.assertGreater(val, 0.0)
                        self.assertLessEqual(val, 1.0)

    @unittest.skipUnless(HAS_TORCH, "需要 PyTorch 执行模型前反向与合成张量测试")
    def test_minigpt_forward_backward_and_kv_cache(self):
        """安装 PyTorch 时验证 MiniGPT 前反向传播、KV-Cache 生成及合成纹理分类集。"""
        import torch
        import model_gpt
        import train_cls_resnet_vit

        cfg = model_gpt.GPTConfig(vocab_size=64, max_seq_len=32, d_model=32, n_layer=2, n_head=4, n_kv_head=2, d_ff=64)
        model = model_gpt.MiniGPT(cfg)
        x = torch.randint(0, 64, (2, 16))
        y = torch.randint(0, 64, (2, 16))
        logits, loss, _ = model(x, targets=y)
        self.assertEqual(logits.shape, (2, 16, 64))
        self.assertIsNotNone(loss)
        loss.backward()

        out = model.generate(x[:1, :4], max_new_tokens=5, temperature=0.0, use_kv_cache=True)
        self.assertEqual(out.shape, (1, 9))

        ds = train_cls_resnet_vit.build_synthetic_pattern_dataset(8, img_size=32, seed=42)
        self.assertEqual(len(ds), 8)


if __name__ == "__main__":
    unittest.main()

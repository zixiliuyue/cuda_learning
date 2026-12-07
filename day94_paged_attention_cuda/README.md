# Day 94: PagedAttention 原生 CUDA Decode Kernel

> 🧩 把 **Day 31（FlashAttention Online Softmax）** 和 **Day 50（PagedAttention 分页 KV Pool）** 真正融合为一个可独立编译的 GPU Kernel，补齐 Day 41–90 只有 Python 逻辑演示、缺少分页注意力 `.cu` 算子的空白。

## 学习目标

1. **掌握** 推理 Decode 阶段如何在 CUDA Kernel 内通过 `block_tables` 从离散物理块读取 K/V
2. **结合** Warp 洗牌归约（`__shfl_down_sync` + `__shfl_sync`）与无额外显存的 **Online Softmax**
3. **理解** 变长批处理下每个 `(seq_id, head_id)` 的寄存器与访存排布设计

---

## 核心流程

```text
  Q[seq, head, :] ──▶ 常驻 Warp 寄存器 (lane 0..31 各持 2 维)
                          │
  for t in 0..ctx_len[seq]:
     logical_blk = t / block_size
     phys_blk    = block_tables[seq][logical_blk]   ← 查页表跳转非连续显存
     读取 K[phys_blk], V[phys_blk] -> Warp 归约算 q·k -> Online Softmax 增量更新 acc
```

---

## 编译与运行

```bash
cd day94_paged_attention_cuda
bash build.sh
./build/paged_attention_cuda
```

## 验收标准

1. 主机端把物理块交错打乱分配给 4 个变长请求（`19, 35, 7, 42`）后，GPU Kernel 输出与 CPU 两遍标准 Softmax 参考实现误差 `< 1e-4`。

## 动手挑战

1. 改为支持 **GQA（Grouped-Query Attention）**：让 `num_kv_heads < num_heads`，通过 `kv_head = head_id / group_size` 共享 KV 缓存页，体会为什么 GQA 能大幅节省 KV Cache 显存。
2. 当序列长度很长（如 `ctx_len = 4096`）时，仅用 1 个 Warp 串行扫所有历史块会算力闲置，查一查 vLLM 是如何做 **Split-K / FlashDecoding** 并行切分序列再二次归约的。

---

## 图解与交互演示

> 🎬 **交互式演示 PPT**：[打开 Day 94 原生 CUDA PagedAttention Kernel 追踪演示](assets/day94_paged_attention_slides.html)（选择变长请求观察 `d_block_tables` 物理块链与单 Warp 32 Lanes Online Softmax 融合流水）。


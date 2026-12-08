#!/usr/bin/env bash
# ==============================================================================
# Win10 WSL2 (Ubuntu 24.04) + RTX 5060 Ti 16GB 一键环境构建脚本
#
# 用途：
#   1. 在 Ubuntu 24.04 中校验 WSL2 与 Windows 宿主 NVIDIA 驱动映射（绝不覆盖 Linux 驱动）
#   2. 安装音频/图像/编译基础系统包（ffmpeg, libsndfile1, libgl1, build-essential 等）
#   3. 创建隔离 Python 虚拟环境，并安装适配 Blackwell (sm_120) 的 PyTorch cu128+
#   4. 按选定专题（core / llm / aigc / cv / all）安装对应训练依赖并执行体检
#
# 示例：
#   bash wsl2_5060ti_labs/env/setup_wsl2_ubuntu24.sh --profile all
#   bash wsl2_5060ti_labs/env/setup_wsl2_ubuntu24.sh --profile llm --dry-run
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LABS_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

PROFILE="all"
CUDA_TAG="cu128"
VENV_DIR="${LABS_DIR}/.venv"
SKIP_APT=0
DRY_RUN=0
HF_MIRROR=""

log_info() {
  printf '[INFO %s] %s\n' "$(date '+%H:%M:%S')" "$*"
}

log_warn() {
  printf '[WARN %s] %s\n' "$(date '+%H:%M:%S')" "$*" >&2
}

log_err() {
  printf '[ERROR %s] %s\n' "$(date '+%H:%M:%S')" "$*" >&2
}

usage() {
  cat <<'EOF'
用法: bash setup_wsl2_ubuntu24.sh [选项]

选项:
  --profile <name>    安装模块档位: core | llm | aigc | cv | all (默认: all)
  --cuda-tag <tag>    PyTorch CUDA 源标签，Blackwell 需 >= cu128 (默认: cu128)
  --venv-dir <path>   虚拟环境路径 (默认: wsl2_5060ti_labs/.venv)
  --hf-mirror <url>   可选 Hugging Face 国内镜像，例如 https://hf-mirror.com
  --skip-apt          跳过 apt 系统基础包安装
  --dry-run           仅打印待执行步骤，不实际修改系统或安装包
  -h, --help          显示本帮助信息
EOF
}

run_cmd() {
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    printf '[DRY-RUN] %s\n' "$*"
  else
    "$@"
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile)
      PROFILE="${2:-}"
      shift 2
      ;;
    --cuda-tag)
      CUDA_TAG="${2:-}"
      shift 2
      ;;
    --venv-dir)
      VENV_DIR="${2:-}"
      shift 2
      ;;
    --hf-mirror)
      HF_MIRROR="${2:-}"
      shift 2
      ;;
    --skip-apt)
      SKIP_APT=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      log_err "未知参数: $1"
      usage
      exit 1
      ;;
  esac
done

case "${PROFILE}" in
  core|llm|aigc|cv|all) ;;
  *)
    log_err "无效 --profile '${PROFILE}'，可选值为 core | llm | aigc | cv | all"
    exit 1
    ;;
esac

log_info "启动 WSL2 环境构建: profile=${PROFILE}, cuda_tag=${CUDA_TAG}, venv=${VENV_DIR}, dry_run=${DRY_RUN}"

# 1. 检测是否在 WSL2 及Windows 盘符路径（9P I/O 会严重拖慢虚拟环境与数据集读取）
if [[ -f /proc/version ]] && grep -qiE 'microsoft|wsl' /proc/version; then
  log_info "已检测到 WSL2 环境。"
else
  log_warn "当前系统未检测到 WSL2 内核标识（可能为原生 Ubuntu），将继续按 Ubuntu 24.04 流程执行。"
fi

if [[ "${VENV_DIR}" == /mnt/[a-zA-Z]/* ]]; then
  log_warn "虚拟环境路径 '${VENV_DIR}' 位于 Windows 挂载盘 (/mnt/*)，跨系统小文件性能会很差！强烈建议放在 ~/ 目录或 WSL2 原生 ext4 目录。"
fi

# 2. 检测 Windows NVIDIA 驱动是否成功透传进 WSL2
#    注意：WSL2 下 GPU 驱动完全由 Windows 宿主机提供，绝对不要在 Ubuntu 内安装 nvidia-driver-*！
if command -v nvidia-smi >/dev/null 2>&1; then
  log_info "检测到 nvidia-smi（Windows 宿主机驱动透传正常）："
  if [[ "${DRY_RUN}" -eq 0 ]]; then
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true
  fi
else
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    log_warn "[DRY-RUN] 未检测到 nvidia-smi，正式运行时请先确认 Windows 10 已安装支持 RTX 5060 Ti 的 NVIDIA 驱动并重启 WSL2 (wsl --shutdown)。"
  else
    log_err "未检测到 nvidia-smi！请先在 Windows 10 安装支持 RTX 5060 Ti 的 NVIDIA 驱动（不要在 WSL2 里 apt install nvidia-driver），并在 PowerShell 执行 wsl --shutdown 后重试。"
    exit 1
  fi
fi

# 3. 安装 Ubuntu 24.04 必要系统依赖（无交互模式，避免卡在提示）
if [[ "${SKIP_APT}" -eq 0 ]]; then
  log_info "准备安装系统基础包（python3-venv / build-essential / ffmpeg / libsndfile1 / libgl1）..."
  SUDO=""
  if [[ "$(id -u)" -ne 0 ]] && command -v sudo >/dev/null 2>&1; then
    SUDO="sudo"
  fi
  if command -v apt-get >/dev/null 2>&1; then
    run_cmd ${SUDO} env DEBIAN_FRONTEND=noninteractive apt-get update -y < /dev/null
    run_cmd ${SUDO} env DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      python3 python3-venv python3-dev build-essential git curl ca-certificates \
      ffmpeg libsndfile1 libgl1 libglib2.0-0 < /dev/null
  else
    log_warn "未检测到 apt-get，跳过系统级依赖安装。"
  fi
else
  log_info "已指定 --skip-apt，跳过系统包安装。"
fi

# 4. 创建 Python 虚拟环境（优先使用 uv，速度比 pip 快数倍）
USE_UV=0
if command -v uv >/dev/null 2>&1; then
  USE_UV=1
  log_info "检测到 uv，将使用 uv 创建虚拟环境与安装依赖。"
fi

if [[ ! -d "${VENV_DIR}" ]]; then
  log_info "创建虚拟环境: ${VENV_DIR}"
  if [[ "${USE_UV}" -eq 1 ]]; then
    run_cmd uv venv "${VENV_DIR}" --python python3
  else
    run_cmd python3 -m venv "${VENV_DIR}"
  fi
else
  log_info "复用已有虚拟环境: ${VENV_DIR}"
fi

VENV_PY="${VENV_DIR}/bin/python"
TORCH_INDEX="https://download.pytorch.org/whl/${CUDA_TAG}"

pip_install() {
  if [[ "${USE_UV}" -eq 1 ]]; then
    run_cmd uv pip install --python "${VENV_PY}" "$@"
  else
    run_cmd "${VENV_PY}" -m pip install "$@"
  fi
}

if [[ "${USE_UV}" -eq 0 ]]; then
  log_info "升级 pip / setuptools / wheel..."
  pip_install --upgrade pip setuptools wheel
fi

# 5. 安装适配 Blackwell (sm_120) 的 PyTorch (cu128+)
log_info "安装 PyTorch + torchvision + torchaudio (${TORCH_INDEX})..."
pip_install --upgrade torch torchvision torchaudio --index-url "${TORCH_INDEX}"

# 6. 安装核心与选定专题依赖
log_info "安装核心基础依赖 (requirements-core.txt)..."
pip_install -r "${SCRIPT_DIR}/env/requirements-core.txt"

if [[ "${PROFILE}" == "llm" || "${PROFILE}" == "all" ]]; then
  log_info "安装方向一依赖：LLM QLoRA 微调 (requirements-llm.txt)..."
  pip_install -r "${SCRIPT_DIR}/env/requirements-llm.txt"
fi

if [[ "${PROFILE}" == "aigc" || "${PROFILE}" == "all" ]]; then
  log_info "安装方向三依赖：图像/语音生成训练 (requirements-aigc.txt)..."
  pip_install -r "${SCRIPT_DIR}/env/requirements-aigc.txt"
fi

if [[ "${PROFILE}" == "cv" || "${PROFILE}" == "all" ]]; then
  log_info "安装方向四依赖：ResNet / ViT / YOLO 视觉训练 (requirements-cv.txt)..."
  pip_install -r "${SCRIPT_DIR}/env/requirements-cv.txt"
fi

# 7. 运行 GPU 算力与依赖体检
log_info "执行 RTX 5060 Ti (sm_120) 环境体检..."
if [[ "${DRY_RUN}" -eq 1 ]]; then
  printf '[DRY-RUN] %s %s\n' "${VENV_PY}" "${SCRIPT_DIR}/env/check_5060ti_env.py"
else
  if [[ -n "${HF_MIRROR}" ]]; then
    log_info "提示：后续下载 Hugging Face 模型时可先执行: export HF_ENDPOINT=${HF_MIRROR}"
  fi
  "${VENV_PY}" "${SCRIPT_DIR}/env/check_5060ti_env.py"
fi

log_info "环境构建完成！激活环境命令: source ${VENV_DIR}/bin/activate"

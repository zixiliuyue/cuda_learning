#!/usr/bin/env bash
# check-secrets.sh —— 轻量级敏感信息预提交扫描脚本（零外部依赖）
#
# 用途：在提交前扫描暂存区改动，拦截常见的硬编码敏感信息，
#       防止 API 密钥、密码、内网地址、私钥等误入仓库。
#
# 安装为 git pre-commit 钩子：
#   ln -sf ../../scripts/check-secrets.sh .git/hooks/pre-commit
#   chmod +x .git/hooks/pre-commit
#
# 手动全量扫描：
#   bash scripts/check-secrets.sh --all
#
# 退出码：发现疑似敏感信息返回 1，否则返回 0。

set -euo pipefail

# 敏感信息正则规则（按需扩展）。使用 ERE。
PATTERNS=(
  # 私钥
  '-----BEGIN (RSA|OPENSSH|EC|DSA|PGP) PRIVATE KEY-----'
  # 硬编码密码/密钥赋值（排除占位符 change-me / <...> / env 引用 / 空值）
  '(password|passwd|secret|api[_-]?key|access[_-]?key|token)[[:space:]]*[:=][[:space:]]*["'"'"']?[A-Za-z0-9/+_-]{6,}'
  # 私有网段 IP（RFC1918）
  '\b(10\.[0-9]{1,3}|192\.168|172\.(1[6-9]|2[0-9]|3[01]))\.[0-9]{1,3}\.[0-9]{1,3}\b'
  # AWS Access Key ID
  'AKIA[0-9A-Z]{16}'
)

# 允许的占位符/示例白名单（命中这些则不算敏感）。
ALLOWLIST='change-me|<[A-Z_]+>|\$\{[A-Z_]+|example\.com|minioadmin|127\.0\.0\.1|0\.0\.0\.0|192\.168\.1\.100|your-|placeholder|dummy'

# 只对命中片段应用占位符规则，文件名及同一行的注释不能豁免真实密钥。
is_allowed() {
  local line="$1" pat="$2" file="$3" matched
  # 私钥和 AWS 密钥没有合法占位符；即使同一行出现示例字样也必须拦截。
  if [[ "$pat" == *'PRIVATE KEY'* || "$pat" == 'AKIA'* ]]; then return 1; fi
  matched=$(printf '%s\n' "$line" | grep -Eio -- "$pat" || true)
  if [[ "$file" == */i18n/locales/* ]] && printf '%s\n' "$line" | grep -Eiq -- "^[[:space:]]*confirmPassword:[[:space:]]*'Confirm Password',[[:space:]]*$"; then return 0; fi
  # 英文翻译仅允许明确的 Password 文案，不豁免整个 i18n 目录。
  if [[ "$file" == */i18n/locales/* && "$matched" =~ ^[Pp]assword:[[:space:]]*[\'\"][Pp]assword$ ]]; then return 0; fi
  [[ -n "$matched" ]] && printf '%s\n' "$matched" | grep -Eiq -- "$ALLOWLIST"
}

scan_text() {
  local text="$1" file="$2" found=0
  for pat in "${PATTERNS[@]}"; do
    # 程序源码中未加引号的赋值通常是变量引用，字符串赋值仍执行检测。
    if [[ ( "$file" == *.go || "$file" == *.js || "$file" == *.vue ) && "$pat" == *'password|passwd|secret|api'* ]]; then
      pat='(password|passwd|secret|api[_-]?key|access[_-]?key|token)[[:space:]]*[:=][[:space:]]*["'"'"'][A-Za-z0-9/+_-]{6,}'
    fi
    while IFS= read -r line; do
      [ -z "$line" ] && continue
      # 文档中通过对象方法读取变量的示例不是硬编码凭据。
      if [[ "$file" == *.md && "$pat" == *'password|passwd|secret|api'* ]] && printf '%s\n' "$line" | grep -Eiq -- '(password|passwd|secret|api[_-]?key|access[_-]?key|token)[[:space:]]*[:=][[:space:]]*[A-Za-z_][A-Za-z0-9_]*\.'; then continue; fi
      # 命中白名单则跳过
      if is_allowed "$line" "$pat" "$file"; then continue; fi
      echo "  [疑似敏感] $file: $line"
      found=1
    # 使用 -- 防止以连字符开头的私钥规则被 grep 当成命令行选项。
    # 保留完整行供白名单判断；只输出匹配片段会丢失占位符等上下文。
    done < <(printf '%s\n' "$text" | grep -Ein -- "$pat" || true)
  done
  return $found
}

RC=0
if [ "${1:-}" = "--all" ]; then
  # git grep 自动跳过二进制文件，并只扫描已跟踪文件，避免逐文件启动多个进程。
  for pat in "${PATTERNS[@]}"; do
    while IFS= read -r line; do
      [ -z "$line" ] && continue
      # 剥离 git grep 的文件名及行号，再根据命中内容判断占位符。
      file=${line%%:*}
      content=${line#*:}; content=${content#*:}
      if is_allowed "$content" "$pat" "$file"; then continue; fi
      # 程序源码仅过滤变量引用，带引号的硬编码值仍须检测。
      if [[ ( "$line" == *.go:* || "$line" == *.js:* || "$line" == *.vue:* ) && "$pat" == *'password|passwd|secret|api'* ]]; then
        printf '%s\n' "$line" | grep -Eiq -- '(password|passwd|secret|api[_-]?key|access[_-]?key|token)[[:space:]]*[:=][[:space:]]*["'"'"'][A-Za-z0-9/+_-]{6,}' || continue
      fi
      # 仅对赋值规则忽略界面翻译和文档中的对象方法调用示例。
      if [[ "$line" == *.md:* && "$pat" == *'password|passwd|secret|api'* ]] && printf '%s\n' "$line" | grep -Eiq -- '(password|passwd|secret|api[_-]?key|access[_-]?key|token)[[:space:]]*[:=][[:space:]]*[A-Za-z_][A-Za-z0-9_]*\.'; then continue; fi
      printf '  [疑似敏感] %s\n' "$line"
      RC=1
    done < <(git grep -I -n -i -E -e "$pat" -- || true)
  done
else
  # 仅扫描暂存区改动
  while IFS= read -r f; do
    [ -f "$f" ] || continue
    content=$(git show ":$f" 2>/dev/null || true)
    scan_text "$content" "$f" || RC=1
  done < <(git diff --cached --name-only --diff-filter=ACM)
fi

if [ "$RC" -ne 0 ]; then
  echo ""
  echo "[check-secrets] 检测到疑似敏感信息，提交被拦截。"
  echo "  - 若为误报，请将占位符加入 ALLOWLIST 或改用环境变量注入。"
  echo "  - 确认无误后可用 'git commit --no-verify' 跳过（不推荐）。"
fi
exit $RC

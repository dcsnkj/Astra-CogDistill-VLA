# ============================================================================
#  Reasoning 蒸馏组：Windows 端一键启动（notebook-799c / notebook-77cc）
# ============================================================================
#
#  用途：在备用实例上并行训练第 3 组（reasoning 蒸馏），不影响 pb-1 上的基线训练。
#
#  前置：799c/77cc 未开 SSH，走 ModelArts Jupyter REST + Terminal WebSocket。
#        你需要本机已有：
#          E:\VS Code\link\ma-pb-sys-terminal.py
#          py -3.9（不要用系统 python，会命中 WindowsApps 占位程序，退出码 9009）
#
#  用法：把下面整段存成
#          <LOCAL_USER_DIR>\Desktop\run_reasoning_799c.ps1
#        然后 PowerShell 里执行：
#          Set-ExecutionPolicy -Scope Process Bypass -Force
#          .\run_reasoning_799c.ps1 -Instance notebook-799c
#
#  换 77cc 就传 -Instance notebook-77cc
# ============================================================================

param(
    [ValidateSet('notebook-799c','notebook-77cc')]
    [string]$Instance = 'notebook-799c',

    # 每组用 4 张卡（reasoning 组只跑 4 shard，剩 4 卡留给别的）
    [int]$NumShards = 4,

    [int]$MaxSteps  = 900
)

$ErrorActionPreference = 'Stop'
$ProjectRoot = '/path/to/workspace/Astra-CogDistill-VLA'
$TerminalScript = 'E:\VS Code\link\ma-pb-sys-terminal.py'

Write-Host "==============================================" -ForegroundColor Cyan
Write-Host " Reasoning 蒸馏组 -> $Instance" -ForegroundColor Cyan
Write-Host "==============================================" -ForegroundColor Cyan

if (-not (Test-Path $TerminalScript)) {
    Write-Error "找不到 $TerminalScript —— 没有它就开不了 799c/77cc 的终端。"
}

# ---------------------------------------------------------------------------
# 第 0 步：只读探针（确认实例活着、盘挂上了、卡空着）
# ---------------------------------------------------------------------------
$probe = Join-Path $env:TEMP 'reasoning_probe.sh'
$probeBody = @'
set -u
echo "=== identity ==="
hostname; whoami
echo "=== 30T mount ==="
mountpoint -q /mnt/sfs-turbo-wangfei && echo "30TB_MOUNTED" || echo "30TB_NOT_MOUNTED"
findmnt -T /mnt/sfs-turbo-wangfei -o SOURCE,TARGET,FSTYPE 2>/dev/null || true
df -h /mnt/sfs-turbo-wangfei 2>/dev/null | tail -1
echo "=== project ==="
test -d /path/to/workspace/Astra-CogDistill-VLA \
  && echo "PROJECT_DIR_EXISTS" || echo "PROJECT_DIR_MISSING"
echo "=== reasoning data ==="
R=/path/to/workspace/Astra-CogDistill-VLA
wc -l "$R/data/manifests/reasoning.jsonl" 2>/dev/null || echo "NO_REASONING_JSONL"
wc -l "$R/data/manifests/steps_enriched.jsonl" 2>/dev/null || echo "NO_STEPS_JSONL"
echo "=== python env ==="
ls -d "$R/.venvA/bin/python" 2>/dev/null || echo "NO_VENVA"
"$R/.venvA/bin/python" -c "import torch,torch_npu;print('npu',torch.npu.device_count())" 2>/dev/null | tail -1
echo "=== NPU usage ==="
npu-smi info 2>/dev/null | grep -oE "[0-9]+ / 65536" | head -8
echo "=== existing trainers ==="
pgrep -af "src/trai[n].py" | wc -l
'@
[System.IO.File]::WriteAllText($probe, $probeBody, (New-Object System.Text.UTF8Encoding($false)))

Write-Host "`n[0/2] 只读探针..." -ForegroundColor Yellow
$env:MODELARTS_INSTANCE_NAME = $Instance
py -3.9 $TerminalScript $probe 120

Write-Host "`n>>> 检查上面输出：" -ForegroundColor Yellow
Write-Host "    - 必须出现 30TB_MOUNTED 和 PROJECT_DIR_EXISTS"
Write-Host "    - reasoning.jsonl 应有 8000+ 行"
Write-Host "    - NPU 各卡显存应接近 3.4G（= 空闲基线）"
$ans = Read-Host "`n探针正常吗？输入 y 继续训练，其他键退出"
if ($ans -ne 'y') { Write-Host "已退出，未启动任何训练。" -ForegroundColor Red; exit }

# ---------------------------------------------------------------------------
# 第 1 步：启动 reasoning 组训练
# ---------------------------------------------------------------------------
$launch = Join-Path $env:TEMP 'reasoning_launch.sh'
$launchBody = @"
set -u
cd $ProjectRoot || exit 1
mkdir -p logs checkpoints

# 已有一组在跑就别重复提交
if [ \$(pgrep -cf 'src/trai[n].py') -gt 0 ]; then
  echo "ALREADY_RUNNING_\$(pgrep -cf 'src/trai[n].py')_TRAINERS_REFUSING_TO_DUPLICATE"
  exit 3
fi

# reasoning 组：mode=reasoning，Part A 训练，lam_reason=0.5（低于动作的 1.0）
for d in \$(seq 0 $(($NumShards-1))); do
  ASCEND_RT_VISIBLE_DEVICES=\$d setsid nohup .venvA/bin/python -u src/train.py \
    --mode reasoning \
    --out checkpoints/qwen35_astra_reasoning/shard_\${d} \
    --bs 4 --accum 4 --max-steps $MaxSteps --save-steps 100 --log-steps 20 \
    --workers 0 --img-size 336 --max-len 1152 --lr_lora 1e-4 \
    --lam-reason 0.5 --frame-cache data/frame_cache \
    > logs/reasoning_d\${d}.log 2>&1 < /dev/null &
done

sleep 10
echo "LAUNCHED \$(pgrep -cf 'src/trai[n].py') TRAINERS"
echo "--- first log lines ---"
for d in \$(seq 0 $(($NumShards-1))); do
  [ -f logs/reasoning_d\${d}.log ] && tail -1 logs/reasoning_d\${d}.log | grep -v Warning
done
"@
[System.IO.File]::WriteAllText($launch, $launchBody, (New-Object System.Text.UTF8Encoding($false)))

Write-Host "`n[1/2] 启动 $NumShards 个 shard 的 reasoning 训练..." -ForegroundColor Yellow
py -3.9 $TerminalScript $launch 150

Remove-Item Env:MODELARTS_INSTANCE_NAME -ErrorAction SilentlyContinue

Write-Host "`n==============================================" -ForegroundColor Green
Write-Host " 已提交。约 2 分钟后用下面的脚本查进度：" -ForegroundColor Green
Write-Host "==============================================" -ForegroundColor Green
Write-Host @"

查进度（另存为 check_reasoning.ps1 后运行，替换 -Instance）：

  `$env:MODELARTS_INSTANCE_NAME='$Instance'
  `$p = Join-Path `$env:TEMP 'chk.sh'
  @'
  cd /path/to/workspace/Astra-CogDistill-VLA
  echo "trainers: `$(pgrep -cf 'src/trai[n].py')"
  for d in 0 1 2 3; do
    f=checkpoints/qwen35_astra_reasoning/shard_`$d/train.log
    [ -f "`$f" ] && echo "shard_`$d: `$(grep -o '\"step\": [0-9]*, \"loss\": [0-9.]*' `$f | tail -1)"
  done
  ls checkpoints/qwen35_astra_reasoning/shard_0/ 2>/dev/null
  '@ | Out-File -FilePath `$p -Encoding ascii
  py -3.9 'E:\VS Code\link\ma-pb-sys-terminal.py' `$p 90

"@ -ForegroundColor Gray

<#
[ABLATION - Bước 3] Chạy tuần tự 15 lượt ablation (phương án C) trên máy đã chạy benchmark.

Cấu hình huấn luyện lấy NGUYÊN VĂN từ Phụ lục 2 của báo cáo (bản PDF cuối).
Mỗi lượt chỉ thêm ĐÚNG MỘT cờ "bỏ bớt" so với lệnh benchmark của tập đó.

Cách dùng (mở PowerShell tại thư mục gốc repo):
    .\scripts\run_ablation.ps1                       # chạy tất cả lượt chưa xong
    .\scripts\run_ablation.ps1 -DryRun               # chỉ in ra các lệnh, không chạy
    .\scripts\run_ablation.ps1 -Only FD001:no_ema    # chạy riêng 1 lượt (có thể liệt kê nhiều, ngăn bởi dấu phẩy)
    .\scripts\run_ablation.ps1 -IncludeRepro         # thêm 5 lượt chạy lại bản đầy đủ (kiểm tra tái lập, ~54 phút)
    .\scripts\run_ablation.ps1 -Python .venv\Scripts\python.exe   # chỉ định python của môi trường ảo
    .\scripts\run_ablation.ps1 -Force                # chạy lại cả những lượt đã xong

Nếu bị lỗi "running scripts is disabled", chạy trước:
    Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

Lượt nào đã có experiments\ablation\<tag>\<TẬP>\run_summary.json thì được BỎ QUA (chạy lại sau khi bị ngắt vẫn an toàn).
Log từng lượt: experiments\ablation\logs\<TẬP>__<tag>.log
#>
param(
    [string]$Python = "python",
    [string[]]$Only = @(),
    [switch]$IncludeRepro,
    [switch]$DryRun,
    [switch]$Force
)

$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"

if (-not (Test-Path "src\train.py")) {
    Write-Host "Hãy chạy script từ thư mục gốc repo (nơi có thư mục src\)." -ForegroundColor Red
    exit 1
}

$Seeds = "17,42,1337,2024,31337"

# ---------------------------------------------------------------------------
# Cấu hình benchmark của mô hình thắng ở từng tập (NGUYÊN VĂN Phụ lục 2)
# ---------------------------------------------------------------------------
$Baselines = [ordered]@{
    "FD001" = @{
        Model = "TemporalTransformer"
        Args  = "--d_model 64 --nhead 8 --num_layers 1 --dim_feedforward 64 --dropout 0.0 --batch_size 128 --lr 0.00012 --warmup_steps 200 --weight_decay 0.0001 --epochs 60 --patience 12"
        Exps  = @("no_ema", "w15", "no_target_z")
    }
    "FD003" = @{
        Model = "TemporalTransformer"
        Args  = "--d_model 64 --nhead 8 --num_layers 1 --dim_feedforward 64 --dropout 0.0 --batch_size 128 --lr 0.00012 --warmup_steps 200 --weight_decay 0.0001 --epochs 60 --patience 12"
        Exps  = @("no_ema", "w15", "no_target_z")
    }
    "FD002" = @{
        Model = "TemporalTransformer"
        Args  = "--d_model 32 --nhead 8 --num_layers 2 --dim_feedforward 128 --dropout 0.2 --batch_size 128 --lr 0.00012 --warmup_steps 200 --weight_decay 0.0001 --epochs 60 --patience 12"
        Exps  = @("no_regime", "w15", "no_target_z")
    }
    "FD004" = @{
        Model = "BiLSTM"
        Args  = "--hidden_dim 96 --num_layers 2 --dropout 0.0 --batch_size 256 --lr 0.0005 --warmup_steps 0 --weight_decay 0.0001 --epochs 60 --patience 12"
        Exps  = @("no_regime", "w15", "no_target_z")
    }
    "ALL" = @{
        Model = "BiLSTM"
        Args  = "--hidden_dim 96 --num_layers 2 --dropout 0.2 --batch_size 256 --lr 0.0005 --warmup_steps 0 --weight_decay 0.0001 --epochs 60 --patience 12"
        Exps  = @("no_regime", "w15", "no_target_z")
    }
}

# Cờ "bỏ bớt" của từng thí nghiệm (mỗi thí nghiệm đúng 1 cờ)
$ExpFlags = @{
    "repro"       = ""                        # bản đầy đủ chạy lại (chỉ khi -IncludeRepro)
    "no_regime"   = "--no_regime_clustering"
    "no_ema"      = "--no_ema"
    "w15"         = "--sequence_length 15"
    "no_target_z" = "--no_normalize_target"
}

# Danh sách lượt chạy
$Runs = @()
foreach ($ds in $Baselines.Keys) {
    $b = $Baselines[$ds]
    $exps = @($b.Exps)
    if ($IncludeRepro) { $exps = @("repro") + $exps }
    foreach ($e in $exps) {
        $Runs += [pscustomobject]@{ Dataset = $ds; Tag = $e; Model = $b.Model; Args = $b.Args; Flag = $ExpFlags[$e] }
    }
}
if ($Only.Count -gt 0) {
    $wanted = @($Only | ForEach-Object { $_ -split "," } | ForEach-Object { $_.Trim() } | Where-Object { $_ })
    $Runs = @($Runs | Where-Object { $wanted -contains "$($_.Dataset):$($_.Tag)" })
    if ($Runs.Count -eq 0) {
        Write-Host "Không có lượt nào khớp -Only $($Only -join ','). Dạng đúng: FD001:no_ema" -ForegroundColor Red
        exit 1
    }
}

# Giữ máy không ngủ trong lúc script chạy
try {
    Add-Type -Namespace Win32 -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);' -ErrorAction Stop
    [void][Win32.Power]::SetThreadExecutionState([uint32]"0x80000001")  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
} catch { Write-Host "(Không bật được chế độ chống ngủ; hãy tự tắt Sleep trong Settings.)" -ForegroundColor Yellow }

$logDir = "experiments\ablation\logs"
New-Item -ItemType Directory -Force $logDir | Out-Null

Write-Host ("=" * 78)
Write-Host " ABLATION STUDY: $($Runs.Count) lượt | python = $Python"
Write-Host ("=" * 78)

$results = @()
$i = 0
foreach ($r in $Runs) {
    $i++
    $done = "experiments\ablation\$($r.Tag)\$($r.Dataset)\run_summary.json"
    $argList = @("-m", "src.train", "--dataset", $r.Dataset, "--model", $r.Model) +
               ($r.Args -split " ") +
               ($(if ($r.Flag) { $r.Flag -split " " } else { @() })) +
               @("--seeds", $Seeds, "--ablation_tag", $r.Tag)
    $cmdText = "$Python " + ($argList -join " ")

    Write-Host ""
    Write-Host "[$i/$($Runs.Count)] $($r.Dataset) | $($r.Model) | $($r.Tag)" -ForegroundColor Cyan
    Write-Host "  $cmdText"

    if ((Test-Path $done) -and -not $Force) {
        Write-Host "  -> ĐÃ XONG trước đó, bỏ qua ($done)" -ForegroundColor DarkGray
        $results += [pscustomobject]@{ Run = "$($r.Dataset):$($r.Tag)"; Status = "đã xong (bỏ qua)"; Minutes = "" }
        continue
    }
    if ($DryRun) { continue }

    $log = Join-Path $logDir "$($r.Dataset)__$($r.Tag).log"
    Set-Content -Path $log -Value "# $cmdText`n# start: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" -Encoding UTF8
    $t0 = Get-Date
    & $Python @argList 2>&1 | ForEach-Object {
        $line = "$_"
        Write-Host $line
        Add-Content -Path $log -Value $line -Encoding UTF8
    }
    $code = $LASTEXITCODE
    $mins = [math]::Round(((Get-Date) - $t0).TotalMinutes, 1)
    Add-Content -Path $log -Value "# end: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') | exit=$code | $mins phút" -Encoding UTF8

    if ($code -eq 0 -and (Test-Path $done)) {
        Write-Host "  -> XONG sau $mins phút" -ForegroundColor Green
        $results += [pscustomobject]@{ Run = "$($r.Dataset):$($r.Tag)"; Status = "OK"; Minutes = $mins }
    } else {
        Write-Host "  -> LỖI (exit=$code). Xem log: $log. Script chạy tiếp lượt sau." -ForegroundColor Red
        $results += [pscustomobject]@{ Run = "$($r.Dataset):$($r.Tag)"; Status = "LỖI exit=$code"; Minutes = $mins }
    }
}

try { [void][Win32.Power]::SetThreadExecutionState([uint32]"0x80000000") } catch {}

if ($DryRun) { Write-Host "`n(DryRun: chưa chạy gì.)"; exit 0 }

Write-Host ""
Write-Host ("=" * 78)
Write-Host " TỔNG KẾT"
Write-Host ("=" * 78)
$results | Format-Table -AutoSize | Out-String | Write-Host

if (@($results | Where-Object { $_.Status -like "LỖI*" }).Count -eq 0) {
    Write-Host "Đang tổng hợp kết quả..." -ForegroundColor Cyan
    & $Python scripts\summarize_ablation.py
} else {
    Write-Host "Có lượt bị lỗi: sửa xong chạy lại script (các lượt đã xong sẽ tự bỏ qua)." -ForegroundColor Yellow
}

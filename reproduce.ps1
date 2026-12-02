[CmdletBinding()]
param(
    [string]$OutputRoot = (Join-Path $PSScriptRoot 'results/reproduction_full'),
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
$launcher = Join-Path $PSScriptRoot 'run.ps1'
$shotBudgets = 1, 2, 4, 8, 16
$seeds = 1, 2, 3
$trainResolutions = 16, 32, 64

function Invoke-ReproductionStep {
    param(
        [string]$Name,
        [string[]]$Command
    )
    Write-Host "[reproduce] $Name"
    if ($DryRun) {
        $display = $Command | ForEach-Object {
            if ($_ -match '\s') { '"' + $_ + '"' } else { $_ }
        }
        Write-Host ("  .\run.ps1 " + ($display -join ' '))
    } else {
        & $launcher @Command
    }
}

Push-Location -LiteralPath $PSScriptRoot
try {
    $workspace = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputRoot)
    $results = Join-Path $workspace 'results'
    $raw = Join-Path $results 'raw'
    $sensitivity = Join-Path $results 'sensitivity-raw'
    $resnet = Join-Path $results 'resnet50-raw'
    $training = Join-Path $results 'resolution_prompt_dev'
    $heldOut = Join-Path $results 'resolution_prompt_final'
    $dtd = Join-Path $results 'reproduction/clip_dtd_vit_b32'

    if (-not $DryRun) {
        if (Test-Path -LiteralPath $workspace) {
            throw "Output directory already exists. Use -OutputRoot to select a new directory: $workspace"
        }
        & $launcher -c 'import sys, torch, clip, matplotlib; sys.exit(None if torch.cuda.is_available() else "A CUDA-capable GPU and CUDA PyTorch are required")'
        New-Item -ItemType Directory -Path $workspace | Out-Null
    }

    Invoke-ReproductionStep 'Download EuroSAT RGB and generate shared splits' @('src/make_eurosat_splits.py')
    Invoke-ReproductionStep 'Train and evaluate baselines (downloads datasets as needed)' @(
        'scripts/sweep.py', '--config', 'configs/baselines.json', '--download', '--output-root', $raw
    )
    Invoke-ReproductionStep 'Summarize baselines' @(
        'scripts/summarize.py', '--root', $raw, '--output', (Join-Path $results 'summary.csv')
    )
    Invoke-ReproductionStep 'Train and evaluate CoOp sensitivity variants' @(
        'scripts/sweep.py', '--config', 'configs/coop_sensitivity.json', '--output-root', $sensitivity
    )
    Invoke-ReproductionStep 'Summarize CoOp sensitivity' @(
        'scripts/summarize.py', '--root', $sensitivity, '--output', (Join-Path $results 'coop-sensitivity.csv')
    )
    Invoke-ReproductionStep 'Run the DTD eight-template zero-shot check' @(
        'scripts/reproduce_clip_dtd.py', '--download', '--output-dir', $dtd
    )
    Invoke-ReproductionStep 'Generate baseline and CoOp sensitivity figures and report' @(
        'scripts/make_report.py', '--root', $workspace
    )
    foreach ($seed in $seeds) {
        Invoke-ReproductionStep "Train and evaluate EuroSAT 16-shot ResNet-50 (seed $seed)" @(
            'scripts/train_resnet50.py', '--dataset', 'eurosat', '--shots', '16',
            '--seed', $seed, '--output-root', $resnet
        )
    }
    Invoke-ReproductionStep 'Summarize EuroSAT 16-shot ResNet-50' @(
        'scripts/summarize.py', '--root', $resnet, '--output', (Join-Path $results 'resnet50-summary.csv')
    )

    foreach ($shots in $shotBudgets) {
        foreach ($seed in $seeds) {
            $trainArgs = @('scripts/train_resolution_prompts.py', '--shots', $shots, '--seed', $seed,
                           '--epochs', '5', '--output-root', $training)
            foreach ($resolution in $trainResolutions) {
                Invoke-ReproductionStep "$shots-shot seed $seed at resolution $resolution" (
                    $trainArgs + @('--mode', 'single', '--train-resolution', $resolution)
                )
            }
            Invoke-ReproductionStep "$shots-shot seed $seed with multi-resolution training" (
                $trainArgs + @('--mode', 'multi')
            )
        }
        Invoke-ReproductionStep "Evaluate $shots-shot checkpoints on held-out EuroSAT" @(
            'scripts/eval_resolution_prompts.py', '--shots', $shots, '--mode', 'test',
            '--development-root', $training, '--output-root', (Join-Path $heldOut "k$shots")
        )
    }
    if (-not $DryRun) {
        Write-Host "Reproduction complete. Results are in $results"
    }
} finally {
    Pop-Location
}

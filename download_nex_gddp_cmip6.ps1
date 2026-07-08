param(
    [string]$DataRoot = "D:\QQ\PhD\cmip6_split",
    [string[]]$Model = @("MPI-ESM1-2-HR", "MRI-ESM2-0", "NorESM2-MM"),
    [int]$Retries = 3,
    [int]$TimeoutSec = 900
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
$BaseUrl = "https://nex-gddp-cmip6.s3.amazonaws.com/NEX-GDDP-CMIP6"

function Write-Log {
    param([string]$Message)
    $stamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Write-Output "[$stamp] $Message"
}

function Get-YearRange {
    param([string]$Scenario)
    if ($Scenario -eq "historical") {
        return 1985..2014
    }
    return 2015..2100
}

function Get-RemoteUrl {
    param([string]$ModelName, [string]$Scenario, [int]$Year)
    $file = "pr_day_${ModelName}_${Scenario}_r1i1p1f1_gn_${Year}.nc"
    return "$BaseUrl/$ModelName/$Scenario/r1i1p1f1/pr/$file"
}

function Get-LocalPath {
    param([string]$ModelName, [string]$Scenario, [int]$Year)
    $file = "pr_day_${ModelName}_${Scenario}_r1i1p1f1_gn_${Year}.nc"
    return Join-Path (Join-Path $DataRoot $ModelName) $file
}

function Get-RemoteSize {
    param([string]$Url)
    $response = Invoke-WebRequest -Uri $Url -Method Head -UseBasicParsing -TimeoutSec 60
    return [int64]$response.Headers["Content-Length"]
}

function Download-One {
    param([string]$ModelName, [string]$Scenario, [int]$Year)
    $url = Get-RemoteUrl -ModelName $ModelName -Scenario $Scenario -Year $Year
    $out = Get-LocalPath -ModelName $ModelName -Scenario $Scenario -Year $Year
    $tmp = "$out.part"
    $dir = Split-Path -Parent $out
    New-Item -ItemType Directory -Force -Path $dir | Out-Null

    $remoteSize = Get-RemoteSize -Url $url
    if ((Test-Path -LiteralPath $out) -and ((Get-Item -LiteralPath $out).Length -eq $remoteSize)) {
        Write-Log "SKIP $out"
        return
    }

    for ($attempt = 1; $attempt -le ($Retries + 1); $attempt++) {
        try {
            Remove-Item -LiteralPath $tmp -Force -ErrorAction SilentlyContinue
            $sw = [Diagnostics.Stopwatch]::StartNew()
            Invoke-WebRequest -Uri $url -OutFile $tmp -UseBasicParsing -TimeoutSec $TimeoutSec
            $sw.Stop()
            $localSize = (Get-Item -LiteralPath $tmp).Length
            if ($localSize -ne $remoteSize) {
                throw "size mismatch local=$localSize remote=$remoteSize"
            }
            Move-Item -LiteralPath $tmp -Destination $out -Force
            $mb = [math]::Round($localSize / 1MB, 1)
            $mbps = [math]::Round(($localSize / 1MB) / [math]::Max($sw.Elapsed.TotalSeconds, 0.1), 2)
            Write-Log "DONE $out MB=$mb seconds=$([math]::Round($sw.Elapsed.TotalSeconds, 1)) MBps=$mbps"
            return
        }
        catch {
            Write-Log "WARN attempt=$attempt $url $($_.Exception.Message)"
            if ($attempt -gt $Retries) {
                throw
            }
            Start-Sleep -Seconds ([math]::Min(60, 5 * $attempt))
        }
    }
}

$scenarios = @("historical", "ssp126", "ssp245", "ssp370", "ssp585")
$planned = 0
foreach ($modelName in $Model) {
    foreach ($scenario in $scenarios) {
        $planned += (Get-YearRange -Scenario $scenario).Count
    }
}
Write-Log "planned_files=$planned models=$($Model -join ',') data_root=$DataRoot"

foreach ($modelName in $Model) {
    foreach ($scenario in $scenarios) {
        foreach ($year in Get-YearRange -Scenario $scenario) {
            Download-One -ModelName $modelName -Scenario $scenario -Year $year
        }
    }
}

Write-Log "complete"

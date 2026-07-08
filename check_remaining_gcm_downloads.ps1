param(
    [string]$DataRoot = "D:\QQ\PhD\cmip6_split",
    [string[]]$Model = @("MPI-ESM1-2-HR", "MRI-ESM2-0", "NorESM2-MM")
)

$scenarios = @("historical", "ssp126", "ssp245", "ssp370", "ssp585")

function Get-YearRange {
    param([string]$Scenario)
    if ($Scenario -eq "historical") {
        return 1985..2014
    }
    return 2015..2100
}

foreach ($modelName in $Model) {
    $expected = 0
    $complete = 0
    $partial = 0
    foreach ($scenario in $scenarios) {
        foreach ($year in Get-YearRange -Scenario $scenario) {
            $expected += 1
            $file = "pr_day_${modelName}_${scenario}_r1i1p1f1_gn_${year}.nc"
            $path = Join-Path (Join-Path $DataRoot $modelName) $file
            if (Test-Path -LiteralPath $path) {
                $complete += 1
            }
            if (Test-Path -LiteralPath "$path.part") {
                $partial += 1
            }
        }
    }
    [pscustomobject]@{
        Model = $modelName
        Complete = $complete
        Expected = $expected
        Partial = $partial
        Remaining = $expected - $complete
        Percent = [math]::Round(100 * $complete / $expected, 1)
    }
}

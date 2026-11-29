# Measure memory for the Phase 2 budget: commit charge, llama-server, and the iGPU.
# Windows PowerShell 5.1, ASCII only (law 18). Reads counters only; changes nothing.
# Usage: powershell -NoProfile -ExecutionPolicy Bypass -File scripts\measure-memory.ps1 [-Label name]

param([string]$Label = "now")

$mem = Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory
$commitGB = [math]::Round($mem.CommittedBytes / 1GB, 2)
$limitGB = [math]::Round($mem.CommitLimit / 1GB, 2)
$headGB = [math]::Round(($mem.CommitLimit - $mem.CommittedBytes) / 1GB, 2)
$availGB = [math]::Round($mem.AvailableBytes / 1GB, 2)

$ls = Get-Process -Name "llama-server" -ErrorAction SilentlyContinue
$lsPriv = 0
$lsWs = 0
$lsIds = @()
foreach ($p in $ls) {
    $lsPriv += $p.PrivateMemorySize64
    $lsWs += $p.WorkingSet64
    $lsIds += $p.Id
}

# GPU Process Memory instances are named like pid_1234_luid_..._phys_0
$gpuDed = 0
$gpuShr = 0
$allDed = 0
$allShr = 0
try {
    $c = Get-Counter -Counter @("\GPU Process Memory(*)\Dedicated Usage", "\GPU Process Memory(*)\Shared Usage") -ErrorAction Stop
    foreach ($s in $c.CounterSamples) {
        $isDed = $s.Path -like "*dedicated usage"
        if ($isDed) { $allDed += $s.CookedValue } else { $allShr += $s.CookedValue }
        foreach ($id in $lsIds) {
            if ($s.InstanceName -like ("pid_" + $id + "_*")) {
                if ($isDed) { $gpuDed += $s.CookedValue } else { $gpuShr += $s.CookedValue }
            }
        }
    }
} catch {
    Write-Output ("GPU counters unavailable: " + $_.Exception.Message)
}

# Hard faults: pages Windows had to read back from disk (page file or mapped files), averaged
# over 5 one-second samples. Page Reads/sec counts read operations; Pages Input/sec counts pages.
$hardReads = -1
$hardPages = -1
try {
    $h = Get-Counter -Counter @("\Memory\Page Reads/sec", "\Memory\Pages Input/sec") -SampleInterval 1 -MaxSamples 5 -ErrorAction Stop
    $r = @()
    $p = @()
    foreach ($set in $h) {
        foreach ($s in $set.CounterSamples) {
            if ($s.Path -like "*page reads/sec") { $r += $s.CookedValue } else { $p += $s.CookedValue }
        }
    }
    $hardReads = [math]::Round(($r | Measure-Object -Average).Average, 1)
    $hardPages = [math]::Round(($p | Measure-Object -Average).Average, 1)
} catch {
    Write-Output ("Fault counters unavailable: " + $_.Exception.Message)
}

$physGB = [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB, 2)

function MB($b) { return [int]($b / 1MB) }

Write-Output ("label={0} commit_gb={1} limit_gb={2} headroom_gb={3} avail_ram_gb={4} phys_ram_gb={5}" -f $Label, $commitGB, $limitGB, $headGB, $availGB, $physGB)
Write-Output ("hard_faults page_reads_per_s={0} pages_input_per_s={1}" -f $hardReads, $hardPages)
Write-Output ("llama_server pids={0} private_mb={1} working_set_mb={2} gpu_dedicated_mb={3} gpu_shared_mb={4}" -f ($lsIds -join ","), (MB $lsPriv), (MB $lsWs), (MB $gpuDed), (MB $gpuShr))
Write-Output ("gpu_all_processes dedicated_mb={0} shared_mb={1}" -f (MB $allDed), (MB $allShr))

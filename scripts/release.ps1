# Release binaries for rating lists (CCRL) and other testers: Windows x86-64, static C runtime
# (no VCRUNTIME140.dll, so no Visual C++ redistributable is needed), one build per CPU class,
# each checked against the bench signatures, packaged with the network into dist\.
#
#   powershell -ExecutionPolicy Bypass -File scripts\release.ps1 -Net <net.bin> [-Name rusty-6.9]
#
# Builds (target\release-<variant>\x86_64-pc-windows-msvc\release\rusty.exe):
#   x86-64-v3          AVX2, BMI2 (PEXT sliders): Intel Haswell and later, AMD Zen 3 and later (AVX-512 and VNNI kernels are
#                      picked at run time where the CPU has them)
#   x86-64-v3-no-pext  the same with magic bitboards: AMD Zen 1 / Zen 2 (microcoded PEXT is slow)
#   x86-64             baseline x86-64 (NNUE kernels still pick AVX2 at run time when present)
# `--target` is explicit so that RUSTFLAGS (with +crt-static) reach rusty only: build scripts and
# proc-macro crates are host artifacts, and proc-macros cannot be built with a static C runtime.
#
# Checks: the classical bench signature in an empty directory equals scripts\bench_signature.txt;
# with -Net, the bench with that network is the same for every build; no build imports
# VCRUNTIME140.dll. The package: dist\<Name>\ (the three executables, brain.bin, a readme) and
# dist\<Name>.zip. The engine finds brain.bin next to its executable when the GUI starts it in
# another directory.
#
# The network is embedded by default (`--features embed`, RUSTY_EMBED_NET): every executable
# carries it, so a GUI or rating list that starts it anywhere plays with the net (without it the
# engine would fall back to the classical evaluation and be rated hundreds of points low);
# brain.bin is then not packaged, and the default EvalFile (brain.bin) means the embedded network:
# no brain.bin file is read, so a stray one can't replace it. -NoEmbed packages brain.bin beside
# the executables instead (-Embed is kept for old command lines and does nothing).
#
# A package for testers needs a released version (no "-dev" in the UCI id) and a licence file
# (COPYING or LICENSE in the repository root: the shakmaty crates are GPL-3.0+, so the binaries
# are a GPL work); both go into it with a source archive (git archive of HEAD, or the source
# files when there is no git metadata). It also needs -Net (no default network: the package must
# carry the net that was chosen for it) and, with git metadata, a clean tree (no changes to tracked
# files and no untracked files in src\), so that the binaries are built from the archived HEAD.
# -Test packages a rehearsal without these checks (and without a net if -Net is not given).
#
# An embedded net replaces the classical fallback, so instead of the classical
# signature the bench in an empty directory must equal the bench with the net file (net=<file>).
#
# Profile-guided builds by default: each variant is first built instrumented, profiled in an
# empty directory (`bench`, then `speedtest` with -Net) and rebuilt with the merged profile.
# This needs `rustup component add llvm-tools-preview`; without llvm-profdata the run stops
# (no silent fall-back to a plain build). Node counts are unchanged; the checks above run on the
# optimised binaries. On rusty-6.9 with net7rwx (x86-64-v3, Linux, 150 k nodes x 16 positions)
# PGO was +3.1 % nps alone and +4.8 % with 15 cores busy (+3.6 % and +2.7 % on 64 openings the
# profile never saw). -NoPgo builds without it (-Pgo is kept
# for old command lines and does nothing).
param(
    [string]$Net = "",
    [string]$Name = "",
    [switch]$NoPackage,
    [switch]$Pgo,
    [switch]$NoPgo,
    [switch]$Embed,
    [switch]$NoEmbed,
    [switch]$Test,
    [int]$PgoNodes = 200000
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$Triple = "x86_64-pc-windows-msvc"
$Variants = @(
    @{ Name = "x86-64-v3"; Cpu = "x86-64-v3"; Features = @() },
    @{ Name = "x86-64-v3-no-pext"; Cpu = "x86-64-v3"; Features = @("--features", "no_pext") },
    @{ Name = "x86-64"; Cpu = "x86-64"; Features = @() }
)

function Invoke-Checked([scriptblock]$Block) {
    & $Block
    if ($LASTEXITCODE -ne 0) { throw "command failed with exit code $LASTEXITCODE" }
}
function Get-BenchNodes([string]$Exe, [string]$NetFile) {
    # Bench in a fresh directory: the default network (embedded, or classical without one), or
    # the given network file (`bench net=<file>`).
    $dir = Join-Path ([System.IO.Path]::GetTempPath()) ("rusty_rel_" + [guid]::NewGuid().ToString("N"))
    New-Item -ItemType Directory -Force $dir | Out-Null
    try {
        $benchArgs = @("bench"); if ($NetFile) { $benchArgs += "net=$NetFile" }
        Push-Location $dir
        try { $line = (& $Exe @benchArgs 2>&1 | Select-String "Nodes searched").Line } finally { Pop-Location }
    } finally {
        Remove-Item -Recurse -Force $dir
    }
    if (-not $line) { throw "no bench output from $Exe" }
    return [long]($line -replace '\D', '')
}
function Test-StaticCrt([string]$Exe) {
    # The import table names every DLL in ASCII; a dynamically linked C runtime shows up as
    # VCRUNTIME140.dll.
    $text = [System.Text.Encoding]::ASCII.GetString([System.IO.File]::ReadAllBytes($Exe))
    return -not ($text -match '(?i)vcruntime140(_1)?\.dll')
}

$expected = [long]((Get-Content "scripts\bench_signature.txt" | Select-String '^\s*\d+\s*$' | Select-Object -First 1).Line.Trim())
if ($Net) {
    if (-not (Test-Path $Net)) { throw "network not found: $Net" }
    $Net = (Resolve-Path $Net).Path
}
$Embed = [bool]$Net -and -not $NoEmbed
if ($Embed) {
    $env:RUSTY_EMBED_NET = $Net
}
$release = -not $NoPackage -and -not $Test
if ($release -and -not $Net) {
    throw "a package needs -Net <net.bin>: there is no default network (-Test for a rehearsal)"
}
if ($release -and (Test-Path ".git") -and (Get-Command git -ErrorAction SilentlyContinue)) {
    $tracked = @(git status --porcelain --untracked-files=no)
    if ($LASTEXITCODE -ne 0) { throw "git status failed" }
    $inSrc = @(git status --porcelain -- src)
    if ($LASTEXITCODE -ne 0) { throw "git status failed" }
    $dirty = @($tracked + $inSrc | Where-Object { $_ } | Sort-Object -Unique)
    if ($dirty.Count -gt 0) {
        throw "the tree has changes ($($dirty.Count): $($dirty[0].Trim())...): commit them so the binaries match the source archive of HEAD (-Test for a rehearsal)"
    }
}
$licence = @("COPYING", "LICENSE", "LICENSE.md", "LICENSE.txt") | Where-Object { Test-Path $_ } | Select-Object -First 1
if ($release -and -not $licence) {
    throw "no licence file (COPYING or LICENSE): the shakmaty crates are GPL-3.0+, so published binaries need one (-Test for a rehearsal)"
}

$UsePgo = -not $NoPgo
if ($UsePgo) {
    $HostTriple = (rustc -vV | Select-String '^host: (.*)$').Matches[0].Groups[1].Value
    $ProfData = Join-Path (rustc --print sysroot) "lib\rustlib\$HostTriple\bin\llvm-profdata.exe"
    if (-not (Test-Path $ProfData)) { throw "llvm-profdata not found ($ProfData): rustup component add llvm-tools-preview (or -NoPgo for a build without PGO)" }
}

function Invoke-ProfileRun([string]$Exe) {
    $dir = Join-Path ([System.IO.Path]::GetTempPath()) ("rusty_relpgo_" + [guid]::NewGuid().ToString("N"))
    New-Item -ItemType Directory -Force $dir | Out-Null
    Push-Location $dir
    try {
        Invoke-Checked { & $Exe bench | Out-Null }
        if ($Net) { Invoke-Checked { & $Exe speedtest "nodes=$PgoNodes" runs=1 "net=$Net" | Out-Null } }
    } finally {
        Pop-Location
        Remove-Item -Recurse -Force $dir
    }
}

$built = @()
$netNodes = $null
foreach ($v in $Variants) {
    if ($Embed) { $v.Features = @($v.Features) + @("--features", "embed") }
    Write-Host "== $($v.Name)$(if ($UsePgo) { ' (PGO)' } else { ' (no PGO)' })$(if ($Embed) { ' (net embedded)' })"
    $targetDir = "target\release-$($v.Name)"
    $flags = "-C target-cpu=$($v.Cpu) -C target-feature=+crt-static"
    try {
        if ($UsePgo) {
            $prof = Join-Path $Root "target\pgo-profiles-$($v.Name)"
            if (Test-Path $prof) { Remove-Item -Recurse -Force $prof }
            New-Item -ItemType Directory -Force $prof | Out-Null
            $profFwd = $prof -replace '\\', '/'
            $env:RUSTFLAGS = "$flags -Cprofile-generate=$profFwd"
            Invoke-Checked { cargo build --release --target $Triple --target-dir "$targetDir-gen" @($v.Features) }
            Invoke-ProfileRun (Join-Path $Root "$targetDir-gen\$Triple\release\rusty.exe")
            Invoke-Checked { & $ProfData merge -o (Join-Path $prof "merged.profdata") $prof }
            $env:RUSTFLAGS = "$flags -Cprofile-use=$profFwd/merged.profdata"
        } else {
            $env:RUSTFLAGS = $flags
        }
        Invoke-Checked { cargo build --release --target $Triple --target-dir $targetDir @($v.Features) }
    } finally {
        Remove-Item Env:\RUSTFLAGS -ErrorAction SilentlyContinue
    }
    $exe = Join-Path $Root "$targetDir\$Triple\release\rusty.exe"
    $nodes = Get-BenchNodes $exe ""
    if ($Embed) {
        $withFile = Get-BenchNodes $exe $Net
        if ($nodes -ne $withFile) { throw "$($v.Name): bench with the embedded net $nodes, with the net file $withFile" }
    } elseif ($nodes -ne $expected) {
        throw "$($v.Name): classical bench $nodes, expected $expected (scripts\bench_signature.txt)"
    }
    if (-not (Test-StaticCrt $exe)) { throw "$($v.Name): imports VCRUNTIME140.dll (static C runtime missing)" }
    $line = "   $(if ($Embed) { 'embedded-net' } else { 'classical' }) bench $nodes ok, static C runtime ok"
    if ($Net) {
        $n = Get-BenchNodes $exe $Net
        if ($null -eq $netNodes) { $netNodes = $n } elseif ($n -ne $netNodes) { throw "$($v.Name): bench with the net $n, other builds $netNodes" }
        $line += ", bench with the net $n"
    }
    Write-Host $line
    $built += @{ Name = $v.Name; Exe = $exe }
}

if ($NoPackage) { exit 0 }
# The version from the start banner ("RustyNNUE 6.9 (AVX2 kernels, ...)"); the first line of
# `bench` is an info string when the net is embedded.
$version = (("quit" | & $built[0].Exe 2>&1 | Where-Object { "$_" -notmatch '^info' } | Select-Object -First 1) -replace ' \(.*$', '').Trim()
if (-not $version) { throw "no start banner from $($built[0].Exe)" }
if ($version -match '-dev' -and -not $Test) { throw "the UCI id '$version' is a development version: set the release number in ENGINE_NAME (-Test for a rehearsal)" }
if (-not $Name) { $Name = ($version -replace '^RustyNNUE\s*', 'rusty-') -replace '\s+', '-' }
$pkg = Join-Path $Root "dist\$Name"
if (Test-Path $pkg) { Remove-Item -Recurse -Force $pkg }
New-Item -ItemType Directory -Force $pkg | Out-Null
foreach ($b in $built) { Copy-Item $b.Exe (Join-Path $pkg "$Name-$($b.Name).exe") }
if ($Net -and -not $Embed) { Copy-Item $Net (Join-Path $pkg "brain.bin") }
if ($licence) { Copy-Item $licence (Join-Path $pkg $licence) }
# The corresponding source (GPL): git archive of HEAD, or the source files of this tree.
$srcZip = Join-Path $pkg "$Name-source.zip"
$git = Get-Command git -ErrorAction SilentlyContinue
if ($git -and (Test-Path ".git")) {
    Invoke-Checked { git archive --format=zip --prefix="$Name-source/" -o $srcZip HEAD }
} else {
    $items = @("Cargo.toml", "Cargo.lock", "README.md", "TESTING.md", "src", "scripts", $licence) | Where-Object { $_ -and (Test-Path $_) }
    Compress-Archive -Path $items -DestinationPath $srcZip
}
$netLines = if ($Embed) {
    @("The network is inside each executable. The EvalFile option loads another network file;",
        "if that file can't be loaded, the embedded network stays in use.")
} else {
    @("brain.bin is the network. Keep it next to the executable (or set the EvalFile option);",
        "without it the engine plays with its classical evaluation.")
}
$readme = @(
    "$version (UCI chess engine)",
    "",
    "$Name-x86-64-v3.exe          Intel Haswell (2013) and later, AMD Zen 3 (2020) and later",
    "$Name-x86-64-v3-no-pext.exe  AMD Zen 1 / Zen 2 (Ryzen 1000-3000, EPYC Naples / Rome)",
    "$Name-x86-64.exe             any other x86-64 CPU",
    "",
    $netLines,
    "UCI options: Threads (default 1), Hash (default 256 MB), SyzygyPath, Move Overhead (default 40 ms),",
    "Ponder, OwnBook (off), EvalFile, UCI_Chess960. No log files are written.",
    "Bench signature (rusty bench): $(if ($Embed) { $netNodes } else { $expected }) nodes.",
    "",
    "Licence: $(if ($licence) { "see $licence" } else { 'none yet (rehearsal package)' }). The source of this build is $Name-source.zip."
)
$readme | Set-Content -Path (Join-Path $pkg "README.txt") -Encoding ASCII
$zip = Join-Path $Root "dist\$Name.zip"
if (Test-Path $zip) { Remove-Item -Force $zip }
Compress-Archive -Path (Join-Path $pkg "*") -DestinationPath $zip
Write-Host "package: $pkg"
Write-Host "zip    : $zip ($([math]::Round((Get-Item $zip).Length / 1MB, 1)) MB)"

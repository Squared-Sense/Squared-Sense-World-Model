<#
.SYNOPSIS
    Regenerates revision figures (optional) and compiles paper/squared_sense.tex
    into paper/squared_sense_revised.pdf.
.EXAMPLE
    .\scripts\build_paper.ps1
    .\scripts\build_paper.ps1 -Figures
#>
param(
    [switch]$Figures
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$PaperDir = Join-Path $RepoRoot "paper"

if ($Figures) {
    Write-Host "Regenerating revision figures..." -ForegroundColor Cyan
    & (Join-Path $RepoRoot ".venv\Scripts\python.exe") (Join-Path $PaperDir "generate_revision_figures.py")
    if ($LASTEXITCODE -ne 0) { throw "Figure generation failed." }
}

Push-Location $PaperDir
try {
    Write-Host "Compiling squared_sense.tex -> squared_sense_revised.pdf..." -ForegroundColor Cyan
    pdflatex -interaction=nonstopmode -halt-on-error -jobname=squared_sense_revised squared_sense.tex | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "pdflatex pass 1 failed." }
    bibtex squared_sense_revised | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "bibtex failed." }
    pdflatex -interaction=nonstopmode -halt-on-error -jobname=squared_sense_revised squared_sense.tex | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "pdflatex pass 2 failed." }
    pdflatex -interaction=nonstopmode -halt-on-error -jobname=squared_sense_revised squared_sense.tex | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "pdflatex pass 3 failed." }
    Write-Host "Build succeeded: paper/squared_sense_revised.pdf" -ForegroundColor Green
} finally {
    Pop-Location
}

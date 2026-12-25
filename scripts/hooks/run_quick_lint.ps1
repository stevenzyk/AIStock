[Console]::InputEncoding = [System.Text.Encoding]::UTF8
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

try {
    $raw = [Console]::In.ReadToEnd()
    if (-not [string]::IsNullOrWhiteSpace($raw)) {
        $payload = $raw | ConvertFrom-Json
        $filePath = ""
        if ($payload.toolCall -and $payload.toolCall.args -and $payload.toolCall.args.Path) {
            $filePath = [string]$payload.toolCall.args.Path
        }

        if ($filePath -match '(?i)\.py$' -and (Test-Path -LiteralPath $filePath)) {
            $pyCandidate = Join-Path $env:LOCALAPPDATA "Programs\Python\Python313\python.exe"
            $py = if (Test-Path -LiteralPath $pyCandidate) { $pyCandidate } else { "python" }
            $errOutput = & $py -m py_compile $filePath 2>&1
            if ($LASTEXITCODE -ne 0) {
                [Console]::Error.WriteLine("Python 语法检查未通过 ($filePath): $errOutput")
            }
        }
    }
}
catch {
    [Console]::Error.WriteLine("run_quick_lint hook error: $($_.Exception.Message)")
}

Write-Output '{}'
exit 0

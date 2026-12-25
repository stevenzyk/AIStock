[Console]::InputEncoding = [System.Text.Encoding]::UTF8
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

try {
    $raw = [Console]::In.ReadToEnd()
    if ([string]::IsNullOrWhiteSpace($raw)) {
        Write-Output '{"decision":"allow"}'
        exit 0
    }

    $payload = $raw | ConvertFrom-Json
    $args = $null
    if ($payload.toolCall -and $payload.toolCall.args) {
        $args = $payload.toolCall.args
    }

    $filePath = ""
    if ($args -and $args.Path) {
        $filePath = [string]$args.Path
    }

    $normalizedPath = $filePath -replace '\\', '/'
    if ($normalizedPath -match '(?i)(?:^|/)src/(?:factors|strategy)/.*\.py$' -and $normalizedPath -notmatch '(?i)test_') {
        $textToInspect = @()
        if ($args.Content) { $textToInspect += [string]$args.Content }
        if ($args.Replacement) { $textToInspect += [string]$args.Replacement }
        if ($args.Edits) {
            foreach ($edit in $args.Edits) {
                if ($edit.Replacement) { $textToInspect += [string]$edit.Replacement }
            }
        }
        $combined = $textToInspect -join "`n"
        if ($combined -match '\.(?:iterrows|itertuples)\s*\(') {
            $resp = @{
                decision = "deny"
                reason   = "刚性红线拦截：严禁在因子/策略模块使用 iterrows()/itertuples() 行级循环，请改用 Pandas/NumPy 向量化运算！"
            } | ConvertTo-Json -Compress
            Write-Output $resp
            exit 0
        }
    }

    Write-Output '{"decision":"allow"}'
    exit 0
}
catch {
    Write-Output '{"decision":"allow"}'
    exit 0
}

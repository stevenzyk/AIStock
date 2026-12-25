[Console]::InputEncoding = [System.Text.Encoding]::UTF8
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

try {
    $raw = [Console]::In.ReadToEnd()
    if ([string]::IsNullOrWhiteSpace($raw)) {
        Write-Output '{"decision":"allow"}'
        exit 0
    }

    $payload = $raw | ConvertFrom-Json
    $cmd = ""
    if ($payload.toolCall -and $payload.toolCall.args -and $payload.toolCall.args.CommandLine) {
        $cmd = [string]$payload.toolCall.args.CommandLine
    }

    if ($cmd -match '(?i)\bgit\s+add\b' -and (
        $cmd -match '(?i)(?:^|[\s"''\\/])\.env(?:\b|[\s"''.]|$)' -or
        $cmd -match '(?i)storage[\\/].*\.(json|db)\b'
    )) {
        $resp = @{
            decision = "deny"
            reason   = "刚性红线拦截：严禁将 .env 或运行期 storage 账本提交至版本库！"
        } | ConvertTo-Json -Compress
        Write-Output $resp
        exit 0
    }

    Write-Output '{"decision":"allow"}'
    exit 0
}
catch {
    Write-Output '{"decision":"allow"}'
    exit 0
}

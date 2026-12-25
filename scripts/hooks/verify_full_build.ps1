[Console]::InputEncoding = [System.Text.Encoding]::UTF8
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

try {
    $null = [Console]::In.ReadToEnd()
}
catch {
}

Write-Output '{"decision":"allow"}'
exit 0

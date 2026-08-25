$line = Get-Content cpolar.log | Select-String -Pattern 'https://[a-z0-9]+\.r[0-9]+\.cpolar\.cn' | Select-Object -First 1
if ($line) {
    Write-Output $line.Matches[0].Value
}

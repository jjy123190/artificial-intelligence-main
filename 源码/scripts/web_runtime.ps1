# Same content fingerprint as backend/runtime_revision.py; no Python setup required.
function Get-WebRuntimeRevision {
    param([string]$Root)
    $base = [IO.Path]::GetFullPath($Root).TrimEnd('\')
    $relativePaths = [Collections.Generic.List[string]]::new()
    foreach ($relative in @('main.py', 'web/dist/index.html')) {
        if (Test-Path -LiteralPath (Join-Path $base $relative) -PathType Leaf) { $relativePaths.Add($relative) }
    }
    foreach ($directory in @('backend', 'core', 'experiments')) {
        $folder = Join-Path $base $directory
        if (Test-Path -LiteralPath $folder -PathType Container) {
            foreach ($file in @(Get-ChildItem -LiteralPath $folder -Filter '*.py' -Recurse -File)) {
                $relativePaths.Add($file.FullName.Substring($base.Length + 1).Replace('\', '/'))
            }
        }
    }
    $relativePaths.Sort([StringComparer]::Ordinal)
    $records = [Text.StringBuilder]::new()
    foreach ($relative in $relativePaths) {
        $digest = (Get-FileHash -LiteralPath (Join-Path $base $relative) -Algorithm SHA256).Hash.ToLowerInvariant()
        [void]$records.Append($relative).Append([char]0).Append($digest).Append([char]10)
    }
    $hasher = [Security.Cryptography.SHA256]::Create()
    try {
        return ([BitConverter]::ToString($hasher.ComputeHash([Text.Encoding]::UTF8.GetBytes($records.ToString())))).Replace('-', '').ToLowerInvariant()
    } finally { $hasher.Dispose() }
}

function Stop-OutdatedWebService {
    param([string]$Root, [int]$Port)
    $entry = Join-Path ([IO.Path]::GetFullPath($Root)) 'main.py'
    $listeners = @(Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Where-Object { $_.LocalAddress -eq '127.0.0.1' })
    if ($listeners.Count -eq 0) { return }
    $processIds = @($listeners | Select-Object -ExpandProperty OwningProcess -Unique)
    foreach ($processId in $processIds) {
        $service = Get-CimInstance Win32_Process -Filter ('ProcessId = ' + [int]$processId)
        if ($null -eq $service -or $service.Name -notmatch '^python(w|3)?\.exe$' -or
            $service.CommandLine.IndexOf($entry, [StringComparison]::OrdinalIgnoreCase) -lt 0 -or
            $service.CommandLine -notmatch ('\bweb\s+--port\s+' + $Port + '\b')) {
            throw 'Cannot restart: the listening process is not this workspace website.'
        }
        $running = Get-Process -Id $processId -ErrorAction Stop
        $children = @(Get-CimInstance Win32_Process -Filter ('ParentProcessId = ' + [int]$processId) | Where-Object { $_.Name -match '^python(w|3)?\.exe$' -and $_.CommandLine -match 'multiprocessing' })
        foreach ($child in $children) { Stop-Process -Id $child.ProcessId -ErrorAction SilentlyContinue }
        Stop-Process -Id $processId -ErrorAction Stop
        if (-not $running.WaitForExit(5000)) { throw 'Website process did not exit within five seconds.' }
    }
}

$ErrorActionPreference = 'Stop'

$packageArgs = @{
  packageName   = 'bg-remover'
  fileType      = 'exe'
  silentArgs    = '/VERYSILENT /SUPPRESSMSGBOXES /NORESTART'
}

# Use the built-in helper to find the software in the Windows Registry
[array]$key = Get-UninstallRegistryKey -SoftwareName 'BG Remover*'

if ($key.Count -gt 0) {
  # Clean quotes from the UninstallString path
  $uninstallFile = $key[0].UninstallString -replace '"', ''
  
  if (Test-Path $uninstallFile) {
    $packageArgs['file'] = $uninstallFile
    Uninstall-ChocolateyPackage @packageArgs
  }
}

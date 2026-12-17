$ErrorActionPreference = 'Stop'

$packageArgs = @{
  packageName    = 'bg-remover'
  fileType       = 'exe'
  url            = 'https://github.com/meeranrashith166-lang/BG-Remover/releases/download/v6.0.1/BG_Remover_Setup.exe'
  silentArgs     = '/VERYSILENT /SUPPRESSMSGBOXES /NORESTART /SP-'
  validExitCodes = @(0)
  checksum       = '8b62b6a55d1e9bd1582256f55e2d861a3c7131db0ceaf54a1644107247ef229d'
  checksumType   = 'sha256'
}

Install-ChocolateyPackage @packageArgs

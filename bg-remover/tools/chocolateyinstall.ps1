$ErrorActionPreference = 'Stop'

$packageArgs = @{
  packageName   = 'bg-remover'
  fileType      = 'exe'
  url           = 'https://github.com/meeranrashith166-lang/BG-Remover/releases/download/v6.0.0/BG_Remover_Setup.exe'
  silentArgs    = '/VERYSILENT /SUPPRESSMSGBOXES /NORESTART /SP-'
  validExitCodes= @(0)
  checksum      = 'bd1168f36a5d879bd0ffe719e4d93f063d3afe74cc69feeccf84ca36ba257953'
  checksumType  = 'sha256'
}

Install-ChocolateyPackage @packageArgs

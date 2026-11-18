$ErrorActionPreference = 'Stop'

$packageArgs = @{
  packageName   = 'bg-remover'
  fileType      = 'exe'
  url           = 'https://github.com/meeranrashith166-lang/BG-Remover/releases/download/v5.0.0/BG_Remover_Setup.exe'
  silentArgs    = '/VERYSILENT /SUPPRESSMSGBOXES /NORESTART /SP-'
  validExitCodes= @(0)
  checksum      = 'da0fb3407ea93af12083d52547feabde844ca9afb415f9b34aa8e2391cd393bb'
  checksumType  = 'sha256'
}

Install-ChocolateyPackage @packageArgs

$ErrorActionPreference = 'Stop'

$packageArgs = @{
  packageName   = 'bg-remover'
  fileType      = 'exe'
  url           = 'https://github.com/meeranrashith166-lang/BG-Remover/releases/download/v5.0.0/BG_Remover_Setup.exe'
  silentArgs    = '/VERYSILENT /SUPPRESSMSGBOXES /NORESTART /SP-'
  validExitCodes= @(0)
  checksum      = '77a6aa2fa91182e86a5f5be23736ba57b7cb44dc6769da9cb9b68fb7030c9f91'
  checksumType  = 'sha256'
}

Install-ChocolateyPackage @packageArgs

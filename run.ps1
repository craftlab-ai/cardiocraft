# Starts the CardioCraft prototype from any directory.
Set-Location -Path $PSScriptRoot
python -m uvicorn api.main:app --reload --app-dir $PSScriptRoot

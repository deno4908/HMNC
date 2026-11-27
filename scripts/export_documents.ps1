param([Parameter(Mandatory=$true)][string]$InputDirectory, [string]$Filter = '*.docx')
$ErrorActionPreference = 'Stop'
$taskDirectory = (Resolve-Path -LiteralPath $InputDirectory).Path
$taskWord = $null
try {
    foreach ($taskFile in Get-ChildItem -LiteralPath $taskDirectory -Filter $Filter -File) {
        $taskWord = New-Object -ComObject Word.Application
        $taskWord.Visible = $false
        $taskWord.DisplayAlerts = 0
        $taskWord.AutomationSecurity = 3
        $taskDocument = $null
        try {
            $taskDocument = $taskWord.Documents.Open($taskFile.FullName, $false, $true, $false)
            $taskDocument.Repaginate()
            $taskPdf = [System.IO.Path]::ChangeExtension($taskFile.FullName, '.pdf')
            $taskDocument.ExportAsFixedFormat($taskPdf, 17)
            Write-Output ('Exported ' + $taskFile.Name + ' -> ' + [System.IO.Path]::GetFileName($taskPdf))
        }
        finally {
            if ($null -ne $taskDocument) {
                $taskDocument.Close(0)
                [void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($taskDocument)
            }
            if ($null -ne $taskWord) {
                try { $taskWord.Quit() }
                catch {
                    if (-not $_.Exception.ToString().Contains('0x800706BA')) { throw }
                }
                [void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($taskWord)
                $taskWord = $null
            }
        }
    }
}
finally {
    if ($null -ne $taskWord) {
        try { $taskWord.Quit() }
        catch {
            if (-not $_.Exception.ToString().Contains('0x800706BA')) { throw }
        }
        [void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($taskWord)
    }
    [GC]::Collect()
    [GC]::WaitForPendingFinalizers()
}

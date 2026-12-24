# Standalone Spark cluster on Windows without Docker: one master and N workers,
# each a separate JVM, all bound to 127.0.0.1. Uses the Spark that ships with pip's pyspark.
#   .\cluster\windows\start-cluster.ps1 -Workers 2 -Cores 2 -Memory 2g
param(
    [int]$Workers = 2,
    [int]$Cores = 2,
    [string]$Memory = "2g",
    [string]$Python = "$env:USERPROFILE\venvs\estudos-ds\Scripts\python.exe",
    [string]$StateDir = "$env:LOCALAPPDATA\spark-cluster"
)
$ErrorActionPreference = "Stop"

$pidFile = Join-Path $StateDir "pids.json"
if (Test-Path $pidFile) {
    throw "A cluster seems to be running ($pidFile exists). Run stop-cluster.ps1 first."
}
if (-not $env:JAVA_HOME) { throw "JAVA_HOME is not set (Spark needs Java 17 or later)." }

$sparkHome = & $Python -c "import os, pyspark; print(os.path.dirname(pyspark.__file__))"
$sparkClass = Join-Path $sparkHome "bin\spark-class.cmd"
New-Item -ItemType Directory -Force (Join-Path $StateDir "logs") | Out-Null

$env:SPARK_HOME = $sparkHome
$env:SPARK_LOCAL_IP = "127.0.0.1"
$env:PYSPARK_PYTHON = $Python

function Start-SparkDaemon($name, [string[]]$arguments) {
    $log = Join-Path $StateDir "logs\$name"
    Start-Process -FilePath $sparkClass -ArgumentList $arguments -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput "$log.out" -RedirectStandardError "$log.log"
}

$procs = @{}
$procs["master"] = (Start-SparkDaemon "master" @(
    "org.apache.spark.deploy.master.Master", "--host", "127.0.0.1", "--port", "7077", "--webui-port", "9090")).Id

$ui = "http://127.0.0.1:9090/json/"
$deadline = (Get-Date).AddSeconds(90)
do {
    Start-Sleep 2
    try { $state = Invoke-RestMethod $ui -TimeoutSec 3 } catch { $state = $null }
} until ($state -or (Get-Date) -gt $deadline)
if (-not $state) { throw "Master did not answer on $ui; see $StateDir\logs\master.log" }

foreach ($i in 1..$Workers) {
    $workDir = Join-Path $StateDir "work$i"
    $procs["worker$i"] = (Start-SparkDaemon "worker$i" @(
        "org.apache.spark.deploy.worker.Worker", "spark://127.0.0.1:7077", "--host", "127.0.0.1",
        "--cores", "$Cores", "--memory", $Memory, "--webui-port", "$(9090 + $i)", "--work-dir", $workDir)).Id
}
$procs | ConvertTo-Json | Set-Content -Encoding utf8 $pidFile

$deadline = (Get-Date).AddSeconds(90)
do {
    Start-Sleep 2
    $state = Invoke-RestMethod $ui -TimeoutSec 3
} until ($state.aliveworkers -ge $Workers -or (Get-Date) -gt $deadline)

"Master  spark://127.0.0.1:7077   UI http://127.0.0.1:9090"
"Workers alive: $($state.aliveworkers) of $Workers, $($state.cores) cores, $($state.memory) MB"
if ($state.aliveworkers -lt $Workers) { Write-Warning "Not every worker registered; see $StateDir\logs" }

param(
    [string]$ModelsDir = ""
)

$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

Write-Host "=== 1. Checking Python architecture & version ==="
python -c "import platform, sys; print(sys.version); assert sys.version_info >= (3, 11); assert platform.architecture()[0] == '64bit', '64-bit Python required for onnxruntime'"

Write-Host "=== 2. Installing kmem[vector,mcp,dev] ==="
python -m pip install -e ".[vector,mcp,dev]"

Write-Host "=== 3. Running kmem doctor ==="
$tmp = Join-Path $env:TEMP ("kmem-win-test-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $tmp | Out-Null
try {
    $env:KMEM_CONFIG_PATH = Join-Path $tmp "config.toml"
    $env:KMEM_DB_PATH = Join-Path $tmp "knowledge.db"
    if ($ModelsDir) {
        $env:KMEM_MODELS_DIR = $ModelsDir
    } else {
        $env:KMEM_MODELS_DIR = Join-Path $tmp "models"
    }

    kmem doctor
    if ($LASTEXITCODE -ne 0) { throw "kmem doctor failed" }

    Write-Host "=== 4. Testing Thai Unicode CLI round-trip ==="
    kmem init
    kmem put user/win-test --summary "ทดสอบภาษาไทยบน Windows" --content "รองรับ UTF-8 และ FTS5" --tags windows,thai
    $lsOut = kmem ls
    if ($lsOut -notmatch "user/win-test") { throw "kmem ls missing node" }
    $searchOut = kmem search "ภาษาไทย" --mode fts
    if ($searchOut -notmatch "user/win-test") { throw "kmem search failed on Thai text" }

    Write-Host "=== 5. Testing kmem-mcp stdio handshake ==="
    python -c "
import json, os, subprocess, sys
env = {**os.environ, 'PYTHONUNBUFFERED': '1', 'PYTHONUTF8': '1'}
reqs = [
    {'jsonrpc': '2.0', 'id': 1, 'method': 'initialize', 'params': {'protocolVersion': '2024-11-05', 'capabilities': {}, 'clientInfo': {'name': 'win-verify', 'version': '0.1'}}},
    {'jsonrpc': '2.0', 'method': 'notifications/initialized'},
    {'jsonrpc': '2.0', 'id': 2, 'method': 'tools/list'},
    {'jsonrpc': '2.0', 'id': 3, 'method': 'tools/call', 'params': {'name': 'kmem_doctor', 'arguments': {'check_model': False}}},
]
payload = '\n'.join(json.dumps(r) for r in reqs) + '\n'
res = subprocess.run([sys.executable, '-u', '-m', 'kmem.mcp_server'], input=payload, capture_output=True, text=True, encoding='utf-8', timeout=20, env=env)
assert res.returncode == 0, res.stderr
msgs = {m.get('id'): m for line in res.stdout.splitlines() if line.strip() for m in [json.loads(line)] if 'id' in m}
tools = [t['name'] for t in msgs[2]['result']['tools']]
assert len(tools) == 10 and 'kmem_doctor' in tools, tools
assert 'FTS5: OK' in msgs[3]['result']['content'][0]['text'], msgs[3]
print('MCP_WIN_OK:', len(tools))
"

    if ($ModelsDir) {
        Write-Host "=== 6. Running kmem doctor --check-model ==="
        kmem doctor --check-model
        if ($LASTEXITCODE -ne 0) { throw "kmem doctor --check-model failed" }
    }
}
finally {
    Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
}

Write-Host "Windows verification PASSED."

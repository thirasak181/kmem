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
import anyio, os, sys
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
async def run():
    env = {**os.environ, 'PYTHONUNBUFFERED': '1', 'PYTHONUTF8': '1'}
    with anyio.fail_after(30):
        async with stdio_client(StdioServerParameters(command=sys.executable, args=['-u', '-m', 'kmem.mcp_server'], env=env)) as (r, w):
            async with ClientSession(r, w) as s:
                await s.initialize()
                tools = await s.list_tools()
                assert len(tools.tools) == 10, [t.name for t in tools.tools]
                print('MCP_WIN_OK:', len(tools.tools))
anyio.run(run)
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

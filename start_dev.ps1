# 一键启动智能出行规划 Agent 平台（本地开发模式：后端 FastAPI + 前端 Vite）
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not $env:UV_INDEX_URL) {
    $env:UV_INDEX_URL = "https://pypi.tuna.tsinghua.edu.cn/simple"
}

if (-not (Test-Path "$Root\.env")) {
    Copy-Item "$Root\.env.example" "$Root\.env"
    Write-Host "[Init] 已从 .env.example 生成默认 .env 配置文件（可在页面右上角『API 设置』或 .env 中填入 Key）" -ForegroundColor Cyan
}

Write-Host "[1/2] 启动后端 FastAPI + LangGraph + FastMCP 服务 (http://127.0.0.1:8000) ..." -ForegroundColor Green
Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location '$Root\backend'; uv run uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload"

Write-Host "[2/2] 启动前端 React + Tailwind 可视化工作台 (http://localhost:5173) ..." -ForegroundColor Green
Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location '$Root\frontend'; npm run dev"

Write-Host "`n启动完成！请在浏览器访问: http://localhost:5173" -ForegroundColor Yellow

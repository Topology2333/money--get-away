"""
FastAPI 应用：游戏 API（new / state / orders / advance），单例 GameEngine + 锁。
"""
import asyncio
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from .debug_simulate import run_debug_simulation
from .game_engine import GameEngine
from .models import DebugSimulateRequest, DebugSimulateResponse, GameState, Order

# 项目根目录（backend 的上一级），用于提供前端页面
_FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"

app = FastAPI(title="投资生存小游戏", description="现金+多资产回合制生存")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_engine = GameEngine()
_lock = asyncio.Lock()


@app.get("/")
async def index():
    """返回前端游戏页面。"""
    index_file = _FRONTEND_DIR / "index.html"
    if not index_file.is_file():
        raise HTTPException(status_code=404, detail="前端页面未找到")
    return FileResponse(index_file)


@app.get("/debug")
async def debug_page():
    """返回调试页（公式 + K 线 + 调参）。"""
    debug_file = _FRONTEND_DIR / "debug.html"
    if not debug_file.is_file():
        raise HTTPException(status_code=404, detail="调试页未找到")
    return FileResponse(debug_file)


@app.post("/debug/simulate", response_model=DebugSimulateResponse)
async def debug_simulate(req: DebugSimulateRequest) -> DebugSimulateResponse:
    """独立仿真，返回指定资产的 price_history 与 volatility_history，支持参数覆盖。"""
    price_history, volatility_history = run_debug_simulation(
        rounds=req.rounds, seed=req.seed, asset=req.asset, overrides=req.overrides
    )
    return DebugSimulateResponse(price_history=price_history, volatility_history=volatility_history)


@app.post("/game/new", response_model=GameState)
async def game_new(seed: Optional[int] = None) -> GameState:
    """创建新对局，返回初始状态。"""
    async with _lock:
        return _engine.new_game(seed=seed)


@app.get("/game/state", response_model=GameState)
async def game_state() -> GameState:
    """返回当前对局状态；未创建则 404。"""
    state = _engine.get_state()
    if state is None:
        raise HTTPException(status_code=404, detail="无进行中的对局，请先 POST /game/new")
    return state


@app.post("/game/orders")
async def game_orders(orders: list[Order]) -> dict:
    """在当前回合内按顺序执行订单。返回更新后的状态与错误列表。"""
    async with _lock:
        try:
            state, errors = _engine.apply_orders(orders)
            return {"state": state, "errors": errors}
        except RuntimeError as e:
            raise HTTPException(status_code=400, detail=str(e))


@app.post("/game/advance", response_model=GameState)
async def game_advance(seed: Optional[int] = None) -> GameState:
    """推进一回合，返回更新后的状态。"""
    async with _lock:
        try:
            return _engine.advance_round(seed=seed)
        except RuntimeError as e:
            raise HTTPException(status_code=400, detail=str(e))

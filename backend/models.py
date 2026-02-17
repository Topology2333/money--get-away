"""
Pydantic 模型：GameState、Order、资产与市场状态枚举等。
"""
from enum import Enum
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


class AssetType(str, Enum):
    A = "A"
    Ba = "Ba"
    Bb = "Bb"
    Gold = "Gold"


class MarketState(str, Enum):
    Bull = "Bull"
    Bear = "Bear"
    Crash = "Crash"


class OrderSide(str, Enum):
    buy = "buy"
    sell = "sell"


class Order(BaseModel):
    asset: AssetType
    side: OrderSide
    amount: float = Field(..., gt=0, description="数量，卖出时可传持仓全部数量表示全部卖出")


class GameState(BaseModel):
    """当前对局状态"""
    round: int = Field(..., description="当前回合 t")
    cash: float = Field(..., description="现金")
    positions: dict[str, float] = Field(
        default_factory=lambda: {"A": 0.0, "Ba": 0.0, "Bb": 0.0, "Gold": 0.0},
        description="各资产持仓数量",
    )
    prices: dict[str, float] = Field(
        default_factory=dict,
        description="各资产当前价格",
    )
    inflation: float = Field(..., description="当前通胀率 X_t")
    market_state: MarketState = Field(..., description="当前市场状态 S_t（仅 A/Ba 使用）")
    crash_countdown: int = Field(
        default=0,
        description="Crash 冷却剩余轮数，0 表示未在冷却",
    )
    bb_hist_low: float = Field(
        default=0.0,
        description="Bb 历史最低价，用于清仓归还计算",
    )
    bb_freeze_rounds: int = Field(
        default=0,
        description="Bb 冻结剩余轮数，>0 时 Bb 不可交易且不参与 SDE 更新",
    )
    volatilities: dict[str, float] = Field(
        default_factory=dict,
        description="各资产当前波动率 σ_{i,t}",
    )
    vix: float = Field(default=0.0, description="市场恐慌指数（各资产 σ 的加权平均）")
    game_over_message: str = Field(
        default="",
        description="清算时提示文案，如「被市场吞没」",
    )
    total_net_worth: float = Field(
        default=0.0,
        description="总净资产（现金 + 持仓按现价卖出扣费后的估值）",
    )
    game_over: bool = Field(default=False, description="是否已清算")
    price_history: list[dict] = Field(
        default_factory=list,
        description="K 线历史，每项 { round, A: {o,h,l,c}, Ba: {...}, ... }，用于前端蜡烛图",
    )

    class Config:
        use_enum_values = True


class Config(BaseModel):
    """可暴露给前端的配置（可选难度等）"""
    initial_cash: float = 10_000.0
    killing_threshold: float = 200.0
    k_buy: float = 0.001
    k_sell: float = 0.003


class DebugSimulateRequest(BaseModel):
    """调试仿真请求：轮数、种子、资产、参数覆盖"""
    rounds: int = Field(default=80, ge=1, le=5000, description="仿真轮数")
    seed: Optional[int] = Field(default=None, description="随机种子")
    asset: Literal["A", "Ba", "Bb", "Gold"] = Field(default="A", description="资产")
    overrides: dict[str, Any] = Field(default_factory=dict, description="参数覆盖，如 lambda, gamma, eta, beta_vol_mom, ma_window, mu_base, sigma_sq_0, momentum_lookback 等")


class DebugSimulateResponse(BaseModel):
    """调试仿真响应：price_history、volatility_history"""
    price_history: list[dict] = Field(..., description="K 线序列，每项含 round 与资产 OHLC")
    volatility_history: list[float] = Field(default_factory=list, description="每轮波动率 σ_t，与 price_history 同长度")

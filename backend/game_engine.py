"""
游戏逻辑：通胀 AR(1)、市场状态、统一 SDE（漂移+动量饱和+引力均线+GARCH+波动率反噬+Student-t+跳跃）、
Bb 清仓/冻结/重启、黄金避险、VIX、清算。
"""
import math
import random
from collections import deque
from typing import Optional, Union

from scipy.stats import t as student_t_dist

from . import params
from .models import AssetType, GameState, MarketState, Order, OrderSide


# 状态名到索引
_STATE_INDEX = {"Bull": 0, "Bear": 1, "Crash": 2}
_INDEX_STATE = ["Bull", "Bear", "Crash"]
_MAX_CANDLES = 200
_MAX_MOMENTUM_L = max(params.MOMENTUM_LOOKBACK_L.values()) if params.MOMENTUM_LOOKBACK_L else 10
_MAX_MA_N = max(params.MA_WINDOW_N.values()) if params.MA_WINDOW_N else 10


def _next_inflation(x_prev: float, rng: random.Random) -> float:
    eps = rng.gauss(0, 1)
    x = params.MU_PI + params.PHI * (x_prev - params.MU_PI) + params.SIGMA_PI * eps
    return max(-0.5, min(0.5, x))


def _next_market_state(
    current: Union[MarketState, str], crash_countdown: int, rng: random.Random
) -> tuple[MarketState, int]:
    name = current.value if hasattr(current, "value") else current
    idx = _STATE_INDEX[name]
    row = params.TRANSITION_MATRIX[idx]
    r = rng.random()
    if r < row[0]:
        next_idx = 0
    elif r < row[0] + row[1]:
        next_idx = 1
    else:
        next_idx = 2
    next_state = MarketState(_INDEX_STATE[next_idx])
    next_countdown = crash_countdown
    if next_state == MarketState.Crash and name != "Crash":
        next_countdown = params.CRASH_COOLDOWN_N
    elif crash_countdown > 0 and next_state == MarketState.Crash:
        next_countdown = crash_countdown - 1
    return next_state, next_countdown


def _student_t_standardized(nu: float, rng: random.Random) -> float:
    """从 Student-t(nu) 抽样并标准化为均值 0、方差 1。要求 nu > 2。"""
    if nu <= 2:
        nu = 2.1
    seed = rng.randint(0, 2**31 - 1)
    z = float(student_t_dist.rvs(df=nu, size=1, random_state=seed)[0])
    std = (nu / (nu - 2)) ** 0.5
    return z / std


def _momentum(return_history: deque, L: int) -> float:
    """过去 L 轮累计收益 M_t。"""
    if L <= 0 or len(return_history) == 0:
        return 0.0
    return sum(list(return_history)[-L:])


def _garch_next(omega: float, alpha: float, beta: float, sigma_sq: float, epsilon_sq: float) -> float:
    """σ²_{t+1} = ω + α*ε²_t + β*σ²_t。"""
    return omega + alpha * epsilon_sq + beta * sigma_sq


def _compute_net_worth(
    cash: float,
    positions: dict[str, float],
    prices: dict[str, float],
) -> float:
    total = cash
    for asset, qty in positions.items():
        if qty <= 0:
            continue
        p = prices.get(asset, 0.0)
        total += qty * p * (1.0 - params.K_SELL)
    return total


def _candle(round_num: int, prices_open: dict[str, float], prices_close: dict[str, float]) -> dict:
    out: dict = {"round": round_num}
    for name in params.ASSETS:
        o = prices_open.get(name, 0.0)
        c = prices_close.get(name, 0.0)
        out[name] = {"o": o, "h": max(o, c), "l": min(o, c), "c": c}
    return out


def _ma_n(asset: str, last_n_prices: dict[str, deque]) -> Optional[float]:
    """最近 n 个收盘价的算术平均；不足 n 个则返回 None（不施加引力项）。"""
    n = params.MA_WINDOW_N.get(asset, 0)
    if n <= 0:
        return None
    d = last_n_prices.get(asset)
    if not d or len(d) < n:
        return None
    arr = list(d)[-n:]
    return sum(arr) / len(arr)


def _unified_sde_return(
    asset: str,
    market_state: Union[MarketState, str],
    sigma_sq: float,
    return_history: deque,
    rng: random.Random,
    price_t: float,
    ma_n: Optional[float] = None,
    extra_drift: float = 0.0,
) -> tuple[float, float, bool]:
    """
    统一 SDE：漂移 μ_base + extra_drift + λ·tanh(γ·M) - η·(P_t/MA-1) + σ_t·z_t + 跳跃；
    σ_t = σ̄·(1 + β·|M|)。返回 (r_t, new_sigma_sq, triggered_neg_jump)。
    """
    state_name = market_state.value if hasattr(market_state, "value") else market_state
    mu_base = params.ASSET_MU[asset][state_name] + extra_drift
    L = params.MOMENTUM_LOOKBACK_L.get(asset, 0)
    M = _momentum(return_history, L)
    lam = params.MOMENTUM_LAMBDA.get(asset, 0.02)
    gamma = params.MOMENTUM_GAMMA.get(asset, 2.0)
    mu_mom = lam * math.tanh(gamma * M)
    drift = mu_base + mu_mom
    if ma_n is not None and ma_n > 1e-12:
        eta = params.ETA_MA.get(asset, 0.1)
        drift -= eta * (price_t / ma_n - 1.0)

    omega, alpha, beta = params.GARCH_OMEGA_ALPHA_BETA[asset]
    nu = params.STUDENT_NU[asset]
    sigma_bar = max(1e-8, sigma_sq ** 0.5)
    beta_mom = params.BETA_VOL_MOM.get(asset, 0.5)
    sigma = sigma_bar * (1.0 + beta_mom * abs(M))
    sigma = max(1e-8, sigma)

    z = _student_t_standardized(nu, rng)
    r_cont = drift + sigma * z

    p_neg = params.JUMP_NEG_PROB.get(asset, 0.0)
    p_pos = params.JUMP_POS_PROB.get(asset, 0.0)
    u = rng.random()
    triggered_neg_jump = False
    if u < p_neg:
        r_t = -1.0 + params.JUMP_NEG_MULT  # 归零
        triggered_neg_jump = True
    elif u < p_neg + p_pos:
        r_t = r_cont + (params.JUMP_POS_MULT - 1.0)
    else:
        r_t = r_cont

    r_t = max(-0.99, min(2.0, r_t))
    epsilon = r_t - drift
    new_sigma_sq = _garch_next(omega, alpha, beta, sigma_sq, epsilon * epsilon)
    new_sigma_sq = max(1e-10, new_sigma_sq)
    return r_t, new_sigma_sq, triggered_neg_jump


class GameEngine:
    def __init__(self) -> None:
        self._state: Optional[GameState] = None
        self._x_prev: float = params.X_0
        self._rng: random.Random = random.Random()
        self._price_history: list[dict] = []
        self._sigma_sq: dict[str, float] = {}
        self._return_history: dict[str, deque] = {}
        self._last_n_prices: dict[str, deque] = {}

    def new_game(self, seed: Optional[int] = None) -> GameState:
        if seed is not None:
            self._rng = random.Random(seed)
        self._x_prev = params.X_0
        prices = {a: params.ASSET_INITIAL_PRICE[a] for a in params.ASSETS}
        self._price_history = [_candle(0, prices, prices)]
        self._sigma_sq = {a: params.ASSET_SIGMA_SQ_0[a] for a in params.ASSETS}
        self._return_history = {a: deque(maxlen=_MAX_MOMENTUM_L) for a in params.ASSETS}
        self._last_n_prices = {a: deque(maxlen=_MAX_MA_N) for a in params.ASSETS}
        volatilities = {a: self._sigma_sq[a] ** 0.5 for a in params.ASSETS}
        vix = sum(volatilities.values()) / len(params.ASSETS) if params.ASSETS else 0.0
        self._state = GameState(
            round=0,
            cash=params.INITIAL_CASH,
            positions={a: 0.0 for a in params.ASSETS},
            prices=prices,
            inflation=params.X_0,
            market_state=MarketState.Bull,
            crash_countdown=0,
            bb_hist_low=params.ASSET_INITIAL_PRICE["Bb"],
            bb_freeze_rounds=0,
            volatilities=volatilities,
            vix=vix,
            game_over_message="",
            total_net_worth=params.INITIAL_CASH,
            game_over=False,
            price_history=self._price_history[-_MAX_CANDLES:],
        )
        return self._state.model_copy(deep=True)

    def get_state(self) -> Optional[GameState]:
        if self._state is None:
            return None
        return self._state.model_copy(deep=True)

    def apply_orders(self, orders: list[Order]) -> tuple[GameState, list[str]]:
        if self._state is None:
            raise RuntimeError("无进行中的对局，请先 POST /game/new")
        if self._state.game_over:
            raise RuntimeError("已清算，请先 POST /game/new 开始新对局")
        state = self._state
        cash = state.cash
        positions = {k: v for k, v in state.positions.items()}
        prices = state.prices
        errors: list[str] = []
        bb_frozen = (state.bb_freeze_rounds or 0) > 0
        for o in orders:
            asset_key = o.asset.value if isinstance(o.asset, AssetType) else o.asset
            if asset_key == "Bb" and bb_frozen:
                errors.append("Bb 处于冻结期，不可交易")
                continue
            price = prices.get(asset_key, 0.0)
            if price <= 0:
                errors.append(f"{asset_key} 价格无效")
                continue
            pos = positions.get(asset_key, 0.0)
            if o.side == OrderSide.buy:
                need = o.amount * price * (1.0 + params.K_BUY)
                if cash < need:
                    errors.append(f"买入 {asset_key} 资金不足：需要 {need:.2f}，当前现金 {cash:.2f}")
                    continue
                cash -= need
                positions[asset_key] = positions.get(asset_key, 0.0) + o.amount
            else:
                if pos < o.amount:
                    errors.append(f"卖出 {asset_key} 持仓不足：需要 {o.amount}，当前 {pos}")
                    continue
                cash += o.amount * price * (1.0 - params.K_SELL)
                positions[asset_key] = pos - o.amount
        self._state = GameState(
            round=state.round,
            cash=cash,
            positions=positions,
            prices=state.prices,
            inflation=state.inflation,
            market_state=state.market_state,
            crash_countdown=state.crash_countdown,
            bb_hist_low=state.bb_hist_low,
            bb_freeze_rounds=state.bb_freeze_rounds,
            volatilities=state.volatilities,
            vix=state.vix,
            game_over_message=state.game_over_message,
            total_net_worth=_compute_net_worth(cash, positions, state.prices),
            game_over=state.game_over,
            price_history=state.price_history,
        )
        return self.get_state(), errors

    def advance_round(self, seed: Optional[int] = None) -> GameState:
        if self._state is None:
            raise RuntimeError("请先调用 new_game")
        if self._state.game_over:
            return self.get_state()

        if seed is not None:
            self._rng = random.Random(seed)
        rng = self._rng
        s = self._state

        x_t = _next_inflation(self._x_prev, rng)
        self._x_prev = x_t
        cash = s.cash * (1.0 - x_t)
        positions = {k: v for k, v in s.positions.items()}
        prices = {k: v for k, v in s.prices.items()}
        market_state, crash_countdown = _next_market_state(
            s.market_state, s.crash_countdown, rng
        )
        bb_hist_low = s.bb_hist_low
        bb_freeze_rounds = max(0, (s.bb_freeze_rounds or 0) - 1)

        returns_this_round: dict[str, float] = {}

        # Bb 冻结时本回合不更新 Bb 价格与 GARCH/动量，仅保持重置价
        if (s.bb_freeze_rounds or 0) > 0:
            prices["Bb"] = params.BB_RESET_PRICE

        # A, Ba：统一 SDE（动量饱和+引力均线+波动率反噬），并记录收益用于 Gold 避险
        for asset in ("A", "Ba"):
            ma_n = _ma_n(asset, self._last_n_prices)
            r_t, new_sq, _ = _unified_sde_return(
                asset, market_state, self._sigma_sq[asset], self._return_history[asset], rng,
                price_t=prices[asset], ma_n=ma_n,
            )
            self._sigma_sq[asset] = new_sq
            self._return_history[asset].append(r_t)
            returns_this_round[asset] = r_t
            prices[asset] = max(0.01, prices[asset] * (1.0 + r_t))
            self._last_n_prices[asset].append(prices[asset])

        r_market = 0.5 * returns_this_round.get("A", 0.0) + 0.5 * returns_this_round.get("Ba", 0.0)
        hedge_term = 0.0
        if market_state in (MarketState.Bear, MarketState.Crash):
            hedge_term = params.GOLD_HEDGE_ALPHA * max(0.0, -r_market)

        # Gold：统一 SDE + 避险项（extra_drift = hedge_term）
        ma_g = _ma_n("Gold", self._last_n_prices)
        r_g, new_sq_g, _ = _unified_sde_return(
            "Gold", market_state, self._sigma_sq["Gold"], self._return_history["Gold"], rng,
            price_t=prices["Gold"], ma_n=ma_g, extra_drift=hedge_term,
        )
        self._sigma_sq["Gold"] = new_sq_g
        self._return_history["Gold"].append(r_g)
        returns_this_round["Gold"] = r_g
        prices["Gold"] = max(0.01, prices["Gold"] * (1.0 + r_g))
        self._last_n_prices["Gold"].append(prices["Gold"])

        # Bb（若未冻结）：统一 SDE；负跳跃则清仓、冻结、重启
        if (s.bb_freeze_rounds or 0) == 0:
            ma_bb = _ma_n("Bb", self._last_n_prices)
            r_bb, new_sq_bb, neg_jump = _unified_sde_return(
                "Bb", market_state, self._sigma_sq["Bb"], self._return_history["Bb"], rng,
                price_t=prices["Bb"], ma_n=ma_bb,
            )
            bb_hist_low = min(bb_hist_low, prices["Bb"])
            prices["Bb"] = max(0.01, prices["Bb"] * (1.0 + r_bb))
            self._return_history["Bb"].append(r_bb)

            if neg_jump:
                pos_bb = positions.get("Bb", 0.0)
                if pos_bb > 0:
                    cash += pos_bb * bb_hist_low * (1.0 - params.K_SELL)
                positions["Bb"] = 0.0
                prices["Bb"] = params.BB_RESET_PRICE
                bb_hist_low = params.BB_RESET_PRICE
                bb_freeze_rounds = params.BB_FREEZE_ROUNDS
                self._sigma_sq["Bb"] = params.ASSET_SIGMA_SQ_0["Bb"]
            else:
                self._sigma_sq["Bb"] = new_sq_bb
            self._last_n_prices["Bb"].append(prices["Bb"])

        volatilities = {a: self._sigma_sq[a] ** 0.5 for a in params.ASSETS}
        vix = sum(volatilities.values()) / len(params.ASSETS) if params.ASSETS else 0.0

        self._price_history.append(_candle(s.round + 1, s.prices, prices))
        total = _compute_net_worth(cash, positions, prices)
        game_over = total < params.KILLING_THRESHOLD
        game_over_message = "被市场吞没" if game_over else ""

        self._state = GameState(
            round=s.round + 1,
            cash=cash,
            positions=positions,
            prices=prices,
            inflation=x_t,
            market_state=market_state,
            crash_countdown=crash_countdown,
            bb_hist_low=bb_hist_low,
            bb_freeze_rounds=bb_freeze_rounds,
            volatilities=volatilities,
            vix=vix,
            game_over_message=game_over_message,
            total_net_worth=total,
            game_over=game_over,
            price_history=self._price_history[-_MAX_CANDLES:],
        )
        return self.get_state()

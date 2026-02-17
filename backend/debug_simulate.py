"""
调试用：单资产 SDE 仿真，支持参数覆盖，返回 price_history 供前端 K 线图使用。
"""
import math
import random
from collections import deque
from typing import Any, Optional

from scipy.stats import t as student_t_dist

from . import params


def _student_t_std(nu: float, rng: random.Random) -> float:
    if nu <= 2:
        nu = 2.1
    seed = rng.randint(0, 2**31 - 1)
    z = float(student_t_dist.rvs(df=nu, size=1, random_state=seed)[0])
    std = (nu / (nu - 2)) ** 0.5
    return z / std


def run_debug_simulation(
    rounds: int,
    seed: Optional[int],
    asset: str,
    overrides: Optional[dict[str, Any]] = None,
) -> tuple[list[dict], list[float]]:
    """
    单资产 SDE 仿真，市场状态固定为 Bull；overrides 覆盖默认参数。
    返回 (price_history, volatility_history)。
    price_history: [ { round, <asset>: { o, h, l, c } }, ... ]
    volatility_history: 每轮使用的 σ_t，与 price_history 同长度。
    """
    overrides = overrides or {}
    rng = random.Random(seed)

    # 默认值（Bull）
    mu_base = overrides.get("mu_base", params.ASSET_MU.get(asset, {}).get("Bull", 0.008))
    lam = overrides.get("lambda", params.MOMENTUM_LAMBDA.get(asset, 0.02))
    gamma = overrides.get("gamma", params.MOMENTUM_GAMMA.get(asset, 2.0))
    eta = overrides.get("eta", params.ETA_MA.get(asset, 0.1))
    beta_mom = overrides.get("beta_vol_mom", params.BETA_VOL_MOM.get(asset, 0.5))
    ma_window = overrides.get("ma_window", params.MA_WINDOW_N.get(asset, 5))
    L = overrides.get("momentum_lookback", params.MOMENTUM_LOOKBACK_L.get(asset, 5))
    garch = params.GARCH_OMEGA_ALPHA_BETA.get(asset, (0.0001, 0.1, 0.85))
    omega_g = overrides.get("garch_omega", garch[0])
    alpha_g = overrides.get("garch_alpha", garch[1])
    beta_g = overrides.get("garch_beta", garch[2])
    nu = overrides.get("nu", params.STUDENT_NU.get(asset, 10))
    sigma_sq_0 = overrides.get("sigma_sq_0")
    if sigma_sq_0 is None:
        sigma_sq_0 = overrides.get("sigma_bar_init")
        if sigma_sq_0 is not None:
            sigma_sq_0 = sigma_sq_0 ** 2
    if sigma_sq_0 is None:
        sigma_sq_0 = params.ASSET_SIGMA_SQ_0.get(asset, 0.0004)
    p_neg = params.JUMP_NEG_PROB.get(asset, 0.0)
    p_pos = params.JUMP_POS_PROB.get(asset, 0.0)

    P = params.ASSET_INITIAL_PRICE.get(asset, 100.0)
    sigma_sq = sigma_sq_0
    return_history: deque = deque(maxlen=max(L, 1))
    last_n_prices: deque = deque(maxlen=max(ma_window, 1))

    price_history: list[dict] = []
    volatility_history: list[float] = []
    sigma_bar_0 = max(1e-8, sigma_sq ** 0.5)
    sigma_0 = sigma_bar_0 * (1.0 + beta_mom * 0.0)  # M=0 at round 0
    volatility_history.append(sigma_0)
    price_history.append({"round": 0, asset: {"o": P, "h": P, "l": P, "c": P}})

    for t in range(1, rounds + 1):
        P_open = P
        M = sum(list(return_history)[-L:]) if L > 0 and return_history else 0.0
        ma_n: Optional[float] = None
        if ma_window > 0 and len(last_n_prices) >= ma_window:
            ma_n = sum(list(last_n_prices)[-ma_window:]) / ma_window

        mu_mom = lam * math.tanh(gamma * M)
        drift = mu_base + mu_mom
        if ma_n is not None and ma_n > 1e-12:
            drift -= eta * (P_open / ma_n - 1.0)

        sigma_bar = max(1e-8, sigma_sq ** 0.5)
        sigma = sigma_bar * (1.0 + beta_mom * abs(M))
        sigma = max(1e-8, sigma)
        volatility_history.append(sigma)

        z = _student_t_std(nu, rng)
        r_cont = drift + sigma * z
        u = rng.random()
        if u < p_neg:
            r_t = -1.0 + params.JUMP_NEG_MULT
        elif u < p_neg + p_pos:
            r_t = r_cont + (params.JUMP_POS_MULT - 1.0)
        else:
            r_t = r_cont
        r_t = max(-0.99, min(2.0, r_t))

        epsilon = r_t - drift
        sigma_sq = omega_g + alpha_g * (epsilon * epsilon) + beta_g * sigma_sq
        sigma_sq = max(1e-10, sigma_sq)

        P = max(0.01, P_open * (1.0 + r_t))
        return_history.append(r_t)
        last_n_prices.append(P)

        price_history.append({
            "round": t,
            asset: {"o": P_open, "h": max(P_open, P), "l": min(P_open, P), "c": P},
        })

    return price_history, volatility_history

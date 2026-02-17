"""
游戏参数与常量。统一 SDE 超参数表、通胀、手续费、市场状态转移等。
"""

# ----- 游戏边界 -----
INITIAL_CASH = 10_000.0
KILLING_THRESHOLD = 200.0  # 总净资产低于此值则清算（被市场吞没）

# ----- 通胀 AR(1) -----
# X_t = mu_pi + phi * (X_{t-1} - mu_pi) + sigma_pi * epsilon_t
# Cash_{t+1} = Cash_t * (1 - X_t)
MU_PI = 0.02       # 长期通胀均值 (2%)
PHI = 0.6          # 自回归系数
SIGMA_PI = 0.01    # 通胀波动
X_0 = 0.02         # 初始通胀率

# ----- 交易手续费 -----
K_BUY = 0.001   # 买入费率 0.1%
K_SELL = 0.003  # 卖出费率 0.3%，k_sell > k_buy

# ----- 市场状态 S ∈ {Bull, Bear, Crash} -----
# 非平稳约束：若当前为 Crash，则在时间窗 T（即 N 轮）内 P(Crash -> Bull) = 0
CRASH_COOLDOWN_N = 3  # 时间窗 T（轮）

TRANSITION_MATRIX = [
    [0.85, 0.12, 0.03],   # Bull -> Bull, Bear, Crash
    [0.15, 0.75, 0.10],   # Bear -> ...
    [0.00, 0.40, 0.60],  # Crash 冷却期内: 不能回 Bull
]

# ----- 统一资产参数表（主公式超参数）-----
ASSETS = ("A", "Ba", "Bb", "Gold")

# 初始价格
ASSET_INITIAL_PRICE = {
    "A": 100.0,
    "Ba": 50.0,
    "Bb": 10.0,
    "Gold": 200.0,
}
BB_RESET_PRICE = 8.0  # Bb 清仓重启后的价格

# 基础收益 μ_i(S)：状态依赖
ASSET_MU = {
    "A":    {"Bull": 0.008,  "Bear": -0.005, "Crash": -0.03 },
    "Ba":   {"Bull": 0.012,  "Bear": -0.008, "Crash": -0.05 },
    "Bb":   {"Bull": 0.0,    "Bear": -0.01,  "Crash": -0.02 },
    "Gold": {"Bull": 0.001,  "Bear": 0.002,  "Crash": 0.003 },
}

# 动量：过去 L 轮累计收益 M_t；饱和项 μ_mom = λ·tanh(γ·Mom) 替代线性 θ*M
MOMENTUM_LOOKBACK_L = {"A": 5, "Ba": 5, "Bb": 3, "Gold": 0}
MOMENTUM_LAMBDA = {"A": 0.015, "Ba": 0.02, "Bb": 0.03, "Gold": 0.005}  # 饱和上界
MOMENTUM_GAMMA = {"A": 2.0, "Ba": 2.0, "Bb": 1.5, "Gold": 2.0}       # tanh 敏感度
# 引力均线：漂移 -η·(P_t/MA(n)-1)；均线窗口 n，引力强度 η
MA_WINDOW_N = {"A": 5, "Ba": 5, "Bb": 3, "Gold": 10}
ETA_MA = {"A": 0.1, "Ba": 0.08, "Bb": 0.05, "Gold": 0.15}
# 波动率反噬：σ_t = σ̄·(1 + β·|Mom|)
BETA_VOL_MOM = {"A": 0.3, "Ba": 0.5, "Bb": 0.8, "Gold": 0.2}

# GARCH(1,1): σ²_{t+1} = ω + α*ε²_t + β*σ²_t；波动回归高 = 快速平复(ω大/β小)，极低 = 波动持续(β大)
GARCH_OMEGA_ALPHA_BETA = {
    "A":    (0.0001, 0.10, 0.85),  # 高回归
    "Ba":   (0.0002, 0.08, 0.90),  # 低
    "Bb":   (0.0005, 0.05, 0.92),  # 极低
    "Gold": (0.00005, 0.15, 0.80), # 极高
}

# 初始方差 σ²_0（可用 GARCH 长期方差 ω/(1-α-β) 或给定）
def _long_run_var(omega: float, alpha: float, beta: float) -> float:
    s = 1.0 - alpha - beta
    return omega / s if s > 1e-8 else omega

ASSET_SIGMA_SQ_0 = {
    "A":    _long_run_var(0.0001, 0.10, 0.85),
    "Ba":   _long_run_var(0.0002, 0.08, 0.90),
    "Bb":   _long_run_var(0.0005, 0.05, 0.92),
    "Gold": _long_run_var(0.00005, 0.15, 0.80),
}

# Student-t 自由度 ν：越小肥尾越重
STUDENT_NU = {"A": 10, "Ba": 5, "Bb": 3, "Gold": 20}

# 跳跃：按资产配置
JUMP_NEG_PROB = {"A": 0.0, "Ba": 0.01, "Bb": 0.05, "Gold": 0.0}
JUMP_POS_PROB = {"A": 0.0, "Ba": 0.005, "Bb": 0.03, "Gold": 0.0}
JUMP_NEG_MULT = 0.0   # 负跳跃价格乘数（归零）
JUMP_POS_MULT = 2.0   # 正跳跃价格乘数（翻倍）

# 黄金避险：当 S in {Bear, Crash} 时漂移 += GOLD_HEDGE_ALPHA * max(0, -r_market)
GOLD_HEDGE_ALPHA = 0.5

# Bb 清仓后冻结轮数 T
BB_FREEZE_ROUNDS = 3

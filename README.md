# 投资生存小游戏

一笔现金 + 通胀 + 多资产（统一 SDE：动量饱和、引力均线、GARCH 随机波动率、波动率反噬、Student-t 肥尾、跳跃）+ 买卖价差。总净资产低于 200 时被清算。尽量存活更久。

## 运行方式

### 1. 安装依赖

```bash
cd /Users/lw2333/Forfun/money
pip install -r requirements.txt
```

依赖：`fastapi`、`uvicorn`、`pydantic`、`scipy`（用于 Student-t 采样）。

### 2. 启动后端

在项目根目录下执行（保证可导入 `backend`）：

```bash
uvicorn backend.main:app --reload --host 127.0.0.1 --port 2333
```

### 3. 打开前端

- **游戏页**：浏览器访问 `http://127.0.0.1:2333/`（根路径即主游戏），或直接打开 `frontend/index.html` 并在页面顶部填写 API 地址（如 `http://127.0.0.1:2333`）。
- **调试页**：访问 `http://127.0.0.1:2333/debug`。用于查看价格生成公式、单资产 K 线、波动率曲线，并可拖动滑竿调参后重新生成。

---

## 规则与公式简述

### 宏观层

- **通胀**：AR(1)，$X_t = \mu_\pi + \phi(X_{t-1} - \mu_\pi) + \sigma_\pi \varepsilon_t$，现金每轮 $Cash \leftarrow Cash \cdot (1 - X_t)$。
- **市场状态**：$S \in \{\mathrm{Bull}, \mathrm{Bear}, \mathrm{Crash}\}$，马尔可夫转移；进入 Crash 后时间窗 $N$ 轮内 $P(\mathrm{Crash} \to \mathrm{Bull}) = 0$。

### 资产价格（统一 SDE）

所有资产共用同一套主公式，通过超参数区分性格：

- **收益率**：$r_t = \mu_{base}(S) + \lambda\tanh(\gamma M_t) - \eta(P_t/MA_n - 1) + \sigma_t z_t + J_t$
- **动量**：$M_t = \sum_{k=1}^{L} r_{t-k}$
- **引力均线**：$MA_n = \frac{1}{n}\sum_{i=1}^{n} P_{t-i}$
- **波动率**：$\sigma_t = \bar{\sigma}(1 + \beta|M_t|)$，其中 $\bar{\sigma}^2$ 由 GARCH(1,1) 更新；噪声 $z_t$ 为 Student-t 标准化。
- **价格**：$P_{t+1} = P_t(1 + r_t)$

$\lambda,\gamma$ 为动量饱和参数；$\eta$ 为均线引力强度；$\beta$ 为波动率反噬系数。

### 资产与特殊机制

- **A**：类股票，中规中矩，动量略均值回归。
- **Ba**：类 BTC，高波动，动量趋势。
- **Bb**：山寨币，高跳跃概率；负跳跃时按历史最低价归还持仓并清零，价格重置为 $P_{reset}$，进入**冻结期** $T$ 轮（期间 Bb 不可交易、不参与 SDE 更新）。
- **Gold**：避险；当 $S \in \{\mathrm{Bear}, \mathrm{Crash}\}$ 时漂移增加 $\alpha_{hedge} \cdot \max(0, -\bar{r}_{market})$。

### 交易与清算

- 买卖均有手续费（卖出费率高于买入）；总净资产 = 现金 + 各持仓按现价卖出（扣费）后的价值。
- 总净资产 &lt; 200 时游戏结束，提示「被市场吞没」。

---

## 前端功能

- **游戏页**（`/` 或 `index.html`）：回合、现金、通胀、市场状态、总净资产、市场恐慌指数 VIX；资产表格（现价、折算现金、持仓、买卖）；四资产 K 线图；VIX 超过阈值时 K 线区轻微震动；Bb 冻结时该行禁用交易。
- **调试页**（`/debug`）：顶部 LaTeX 公式；单资产 K 线 + 下方波动率 $\sigma_t$ 曲线；右侧滑竿调参（$\lambda,\gamma,\eta,\beta,n,\mu,\sigma_0,L$ 等）及「生成」按钮，调用后端仿真并刷新图表。

---

## API 概览

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/` | 返回游戏页 `frontend/index.html` |
| GET | `/debug` | 返回调试页 `frontend/debug.html` |
| POST | `/game/new` | 创建新对局，可选 query `seed` |
| GET | `/game/state` | 当前对局状态，无则 404 |
| POST | `/game/orders` | 提交订单，body: `Order[]` |
| POST | `/game/advance` | 推进一回合，可选 query `seed` |
| POST | `/debug/simulate` | 调试仿真，body: `{ rounds, seed?, asset?, overrides? }`，返回 `price_history`、`volatility_history` |

---

## 项目结构

```
money/
  backend/
    __init__.py
    main.py          # FastAPI 路由
    game_engine.py   # 游戏逻辑（通胀、状态、统一 SDE、Bb 冻结、Gold 避险、VIX）
    debug_simulate.py # 调试用单资产仿真（带参数覆盖）
    models.py        # Pydantic：GameState, Order, DebugSimulateRequest/Response 等
    params.py        # 常量与超参数（通胀、手续费、状态转移、各资产 μ/λ/γ/η/β/GARCH/ν/跳跃等）
  frontend/
    index.html       # 游戏页
    debug.html       # 调试页（公式 + K 线 + 波动率图 + 调参）
  requirements.txt
  README.md
```

---

## 参数与调参

- 初始现金 10000，清算线 200；通胀、手续费、Crash 冷却 $N$、各资产 $\mu(S)$、$\lambda,\gamma,\eta,\beta$、MA 窗口 $n$、GARCH、Student-t 自由度 $\nu$、跳跃概率、Gold 避险系数、Bb 冻结轮数等均在 `backend/params.py` 中集中配置，可按需修改。调试页通过 `POST /debug/simulate` 的 `overrides` 覆盖部分参数进行单资产仿真，不影响主游戏默认配置。

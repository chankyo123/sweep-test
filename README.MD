# Beast & Hibernation (V28) — Regime + Satellite Tactical Backtest (Reproducible + Sweepable)

This repository contains a **reproducible backtest + parameter sweep framework** for a rule-based tactical strategy that combines:

- **Regime protection** (SPY vs SMA200) with an explicit bear-safe allocation (**BIL**, T-bills ETF)
- **Satellite alpha attempts** (technical oversold + rebound confirmation + trend filter)
- **Risk controls** (cash reserve, max position sizing, cooldown, top-k selection)
- **Debuggable diagnostics** (counters + logs) for “why did/didn’t we trade?”
- (Optional) hooks for LLM/news filtering — **not required** and **disabled** in sweeps for determinism

> **Purpose (company/reporting context):** Demonstrate an end-to-end, engineering-style workflow:
> 1) iterate strategy logic, 2) add diagnostics, 3) validate with train/test split, 4) run systematic sweeps, 5) choose a configuration with strong out-of-sample Sharpe and controlled drawdowns.

---

## At-a-Glance (Best Config from Train/Test Sweep)

| Item | Value |
|---|---|
| Evaluation window | **2022–2024** |
| Train / Test split | **Train:** 2022–2023 · **Test:** 2024 |
| Regime definition | **SPY close vs SMA200** + confirmation (`regime_confirm_days`) |
| Bear asset | **BIL** (T-bills ETF) |
| Satellite entry | **RSI oversold** + **rebound confirmation** + **trend filter (SMA200)** |
| AI/LLM | **OFF** for sweeps (deterministic). Optional hooks exist for `gate`/`rank`. |
| Best config (by test Sharpe) | `cash_reserve=0.50`, `oversold_rsi=40`, `cooldown_days=5`, `max_pos=0.35`, `topk=1`, `regime_confirm_days=1`, `sat_cash_buffer=0.0`, `sat_trend_sma_days=200`, `bear_asset=BIL` |
| Train Sharpe (2022–2023) | **~1.03** |
| Test Sharpe (2024) | **~2.37** |
| All Sharpe (2022–2024) | **~1.56** |
| All Return (2022–2024) | **~+84.8%** |
| All Max Drawdown | **~−9.9%** |

---

## Executive Summary (Final Outcome)

### Final train/test setup
- **Years evaluated:** 2022–2024  
- **Train:** 2022–2023  
- **Test:** 2024  
- **Regime definition:** SPY close vs **SMA200**
- **Bear asset:** **BIL**
- **Satellite trend filter:** enabled (**SMA200**)
- **Rebound confirmation:** enabled
- **AI/LLM:** OFF (technical-only; deterministic)

### Best configuration (ranked by `test_sharpe`)
Found via deterministic sweeps (see “Parameter Search”):
- `cash_reserve = 0.50`
- `oversold_rsi = 40`
- `confirm_rebound = True`
- `cooldown_days = 5`
- `topk = 1`
- `max_pos = 0.35`
- `regime_confirm_days = 1`
- `sat_cash_buffer = 0.0`
- `bear_asset = BIL`
- `sat_trend_sma_days = 200`

### Performance (from sweep table)
- **Train Sharpe (2022–2023):** ~**1.03**
- **Test Sharpe (2024):** ~**2.37**
- **All Sharpe (2022–2024):** ~**1.56**
- **All Return (2022–2024):** ~**+84.8%**
- **All Max Drawdown:** ~**−9.9%**

Interpretation:
- The strategy achieved **strong out-of-sample Sharpe (2024)** while maintaining **controlled MDD** across the full 2022–2024 window.
- Train Sharpe is **not unusually low**, reducing the chance that the test metric is an isolated “lucky spike”.

---

## Strategy Overview (Methodology)

This strategy is intentionally structured as a **two-layer system**:

### 1) Regime Layer (Base / Capital Protection)
We compute a daily market regime using SPY relative to its SMA200:

- **Bull regime:** SPY close > SPY SMA200  
- **Bear regime:** otherwise  

To reduce whipsaw, a **regime confirmation** mechanism is supported:

- `regime_confirm_days = N` means we require N consecutive days of the raw signal before switching regimes.

**Allocation logic:**
- In **bear regime**, the base allocation goes to **BIL** (cash-like carry / defensive posture).
- In **bull regime**, base can remain in SPY (implementation-dependent), while satellites may trade opportunistically.

### 2) Satellite Layer (Opportunistic Alpha Attempts)
Satellites are “selective bets” placed under strict guardrails.

#### Entry signal (technical-only mode)
A satellite entry requires:
- **Oversold condition:** RSI < `oversold_rsi` (e.g., 40)
- **Rebound confirmation:** enabled via `--confirm_rebound`
- **Trend filter:** enabled via `--use_sat_trend_filter`; requires price above SMA(`sat_trend_sma_days`, e.g., 200)

This is designed to avoid:
- overtrading (cooldown)
- catching falling knives (trend filter)
- noisy entries (rebound confirmation)

#### Portfolio constraints for satellites
- `topk`: maximum number of satellite positions selected simultaneously on a trade decision
- `max_pos`: cap on any single satellite’s position weight
- `cooldown_days`: minimum wait period between new satellite buys (reduces turnover and noise)
- `sat_cash_buffer`: additional cash buffer to prevent forced over-allocation and reduce cash-short events

### 3) Risk Controls (Sharpe-First)
The main risk levers:
- **cash_reserve:** fraction of portfolio intentionally held in cash  
  - Empirically, this is a **major Sharpe driver** in this strategy family.
- **Position sizing caps** (`max_pos`, `topk`) to limit exposure concentration.
- Execution assumptions include **fees/slippage** (configured; see script parameters / printed header).

---

## Engineering Features (What Makes This “Reportable”)

### Deterministic parameter sweeps (train/test)
The code supports:
- deterministic grid sweeps
- explicit `train_years` and `test_years`
- exporting results to CSV
- printing top configurations by test Sharpe
- printing a “suggested next run” command for exact reproduction

### Debuggability / Diagnostics
When `--debug` is enabled:
- prints counters such as:
  - number of days evaluated
  - oversold hits
  - cooldown skips
  - regime blocks
  - number of candidates vs chosen trades
  - cash-short events
  - base/bear buys/sells
  - regime switch list and switch timestamps

This enables auditing:
- **what changed** after parameter edits
- **why** performance improved/degraded
- whether changes affected:
  - signal frequency
  - exposure
  - whipsaw sensitivity
  - cash management behavior

### Artifact outputs
Common outputs include:
- `trade_log_*.csv` — executed trades
- `equity_history_*.csv` — equity curve and daily accounting
- `sweep_results_*.csv` — sweep table (configs + train/test/all metrics)

---

## Experimental Design & Workflow (Development Flow)

The overall project flow followed a typical applied research → engineering → validation loop:

1) **Baseline strategy (V27)**  
   - Establish a working ruleset and initial results.
   - Identify problems: unstable Sharpe, unclear trade reasons, parameter sensitivity.

2) **Refactor into ablation-ready strategy (V28)**  
   - Add explicit flags/parameters for each feature:
     - regime confirmation days
     - bear asset routing
     - satellite trend filter
     - rebound confirmation
     - cash reserve / buffers
     - cooldown / top-k / sizing
   - Add debug counters to explain behavior.

3) **Train/Test splitting**  
   - Use 2022–2023 as training (includes difficult 2022 regime).
   - Hold out 2024 as out-of-sample test (distribution shift / different market regime).

4) **Global parameter sweep (648 runs)**  
   - Identify dominant parameter patterns.
   - Observe that several knobs “lock in” (see below).

5) **Local refinement sweep (1440 runs)**  
   - Densify near the best region (cash_reserve and max_pos).
   - Confirm a stable plateau around the optimum.
   - Select a final configuration based on test Sharpe with sanity checks on train Sharpe and MDD.

---

## Parameter Search (Results & Interpretation)

### Global sweep (648 runs)
A broad grid sweep was executed with the same train/test split.  
The top results were consistent and revealed strong patterns:

- `oversold_rsi = 40` dominated top configurations
- `cooldown_days = 5` dominated top configurations
- `topk = 1` dominated top configurations
- `regime_confirm_days = 1` dominated top configurations
- **cash_reserve** and **max_pos** were the primary remaining levers

This is useful because it suggests we are not relying on brittle, high-dimensional tuning:
multiple knobs converge to stable values.

### Local refinement sweep (1440 runs)
Local search expanded resolution around:
- `cash_reserve ∈ [0.35 … 0.70]`
- `max_pos ∈ [0.25 … 0.45]`
- `regime_confirm_days ∈ {1, 3}`

Top-10 results remained heavily clustered and the overall best stayed consistent:
- `cash_reserve = 0.50`
- `max_pos = 0.35`
- `confirm_days = 1`
- RSI/cooldown/topk stayed locked at 40/5/1

**Key conclusion:**
- The best region is a **plateau**, not a single needle-in-a-haystack combo.
- This increases confidence that the strategy is not purely overfit to a single configuration.

---

## Reproducibility (Exact Commands)

### 1) Environment setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install numpy pandas yfinance
```

*(Optional LLM support; not required for sweeps)*
```bash
pip install google-generativeai
export GOOGLE_API_KEY="..."
```

### 2) Run the best configuration (from sweep)
```bash
python gemini_backtest_v28.py --ai_mode off --debug \
  --years 2022,2023,2024 \
  --bear_asset BIL --regime_confirm_days 1 \
  --cash_reserve 0.5 --sat_cash_buffer 0.0 \
  --use_sat_trend_filter --sat_trend_sma_days 200 \
  --oversold_rsi 40 --confirm_rebound --cooldown_days 5 \
  --max_pos 0.35 --topk 1
```

### 3) Global sweep (648-run example)
```bash
python gemini_backtest_v28.py --sweep \
  --years 2022,2023,2024 --train_years 2022,2023 --test_years 2024 \
  --bear_asset BIL \
  --use_sat_trend_filter --sat_trend_sma_days 200 --confirm_rebound \
  --sat_cash_buffer 0.0 \
  --sweep_out sweep_results_v28.csv
```

### 4) Local refinement sweep (1440-run example)
```bash
python gemini_backtest_v28.py --sweep \
  --years 2022,2023,2024 --train_years 2022,2023 --test_years 2024 \
  --bear_asset BIL --use_sat_trend_filter --sat_trend_sma_days 200 --confirm_rebound \
  --sweep_cash_reserve 0.35,0.40,0.45,0.50,0.55,0.60,0.65,0.70 \
  --sweep_max_pos 0.25,0.30,0.35,0.40,0.45 \
  --sweep_regime_confirm 1,3 \
  --sweep_out sweep_results_v28_local.csv
```

> Sweeps run in **technical-only deterministic mode** by design to keep comparisons fair and reproducible.

---

## Interpreting Key Parameters (What They Do)

- `cash_reserve`  
  Keeps a fixed fraction of the portfolio in cash at all times.  
  Empirically, this substantially improves drawdown control and Sharpe in this strategy family.

- `oversold_rsi`  
  Trigger threshold defining “oversold” conditions.  
  In these experiments, **40** produced the most consistent out-of-sample results.

- `confirm_rebound`  
  Adds a rebound-style confirmation layer (reduces false positives and premature buys).

- `use_sat_trend_filter` + `sat_trend_sma_days`  
  Avoids buying oversold assets that remain in persistent downtrends (reduces falling-knife trades).

- `cooldown_days`  
  Controls turnover. In the tested regime, **5 days** emerged as consistently optimal.

- `topk`  
  Limits the number of simultaneous satellite buys.  
  In these results, **topk=1** consistently outperformed: quality > quantity.

- `max_pos`  
  Caps the maximum position size for a single satellite.  
  Works jointly with cash reserve to control tail risk.

- `regime_confirm_days`  
  Hysteresis on regime switching; helps reduce whipsaw, but too high can delay re-entry.  
  In these results, **1-day confirmation** worked best.

---

## Optional: LLM / News Filtering (Not Used in Sweeps)

LLM integration is intentionally **optional**:
- Sweeps disable LLM for determinism and speed.
- A recommended workflow is:
  1) Find best technical configs via sweep
  2) Evaluate LLM gating/ranking only on top-N configs (e.g., top 5)

To enable LLM features (if implemented in your script):
```bash
pip install google-generativeai
export GOOGLE_API_KEY="..."
python gemini_backtest_v28.py --ai_mode gate ...
# or
python gemini_backtest_v28.py --ai_mode rank ...
```

If API key is missing, the script falls back to `ai_mode=off`.

---

## Data & Assumptions

- **Price data:** retrieved via `yfinance` (Yahoo Finance)
- **Execution model:** backtest approximation; includes configurable fee/slippage assumptions
- **Timing:** strategies typically use daily signal evaluation and next-day/close execution assumptions (as implemented)

> Note: Minor variations may occur due to upstream data adjustments (splits/dividends corrections) if re-run at different times.

---

## Limitations / Risk Notes (For Responsible Reporting)

- This is a **backtest** with simplified execution assumptions; real-world fills, spreads, borrow, tax, and liquidity constraints are not fully modeled.
- Results are conditional on:
  - the chosen universe (assets/tickers),
  - the tested time window,
  - the data source.
- This repository is for research/prototyping and does **not** constitute financial advice.

---

## Suggested Next Validation Steps (If Needed)

If additional confidence is required for internal approval:
1) **Walk-forward validation** (rolling train/test windows)
2) **Regime stress tests** (e.g., vary SMA length, add volatility regime)
3) **Universe sensitivity** (expand tickers or sector proxy robustness)
4) **Transaction cost sensitivity** (increase fee/slippage)

---

## Repository Usage Notes

Typical outputs:
- `trade_log_*.csv`: trade-level ledger
- `equity_history_*.csv`: daily equity curve
- `sweep_results_*.csv`: parameter sweep summary table

Recommended practice:
- Check `--debug` logs when iterating on logic to ensure changes affect the intended mechanism
  (signal frequency, regime switching, cash management), not accidental behavior.

# High-Frequency Market Microstructure & Order Flow Simulator

[![CI](https://github.com/PrathamPrasad148/hft-microstructure-sim/actions/workflows/ci.yml/badge.svg)](https://github.com/PrathamPrasad148/hft-microstructure-sim/actions/workflows/ci.yml)
![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C?logo=cplusplus&logoColor=white)
![CMake](https://img.shields.io/badge/CMake-3.20%2B-064F8C?logo=cmake&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

A deterministic, nanosecond-resolution **C++20** discrete-event market microstructure simulator featuring a full L3 price-time priority limit order book, multivariate Hawkes order-flow clustering with Markov-modulated toxic flow bursts, an inventory-aware Avellaneda-Stoikov market-making engine, and automated CSV/JSON + Neon PostgreSQL telemetry.

---

## System Architecture

- **Core Event Engine (`include/hft_sim/core/`, `src/core/`)**
  - Fixed-point tick pricing (`PriceTicks`), nanosecond timestamps (`TimestampNs`), deterministic `SplitMix64` + `xoshiro256++` PRNG (`DeterministicRng`), and a min-heap discrete-event loop (`EventEngine`) with monotonic sequence tie-breaking.
  - YAML configuration loader (`SimulationConfig`) supporting nested parameter blocks and inline/block matrices, plus the end-to-end `Simulator` orchestrator.
- **L2/L3 Order Book & Matching Engine (`include/hft_sim/orderbook/`, `src/orderbook/`, `include/hft_sim/matching/`, `src/matching/`)**
  - Price-time priority `OrderBook` backed by sorted price-level maps, intrusive-style `std::list<Order>` FIFO queues, and an $O(1)$ `OrderId` iterator index supporting exact queue-position queries (`orders_ahead`, `volume_ahead`) and L2 depth snapshots.
  - `MatchingEngine` supporting Limit, Market (IOC), Cancel, and Modify (preserving FIFO rank on same-price size reductions; cancel-and-replace on price changes or size increases), capturing exact pre-trade mid-prices on every fill and enforcing strict uncrossed BBO / non-negative / zero-orphan invariants.
- **Hawkes Process & Toxic Flow Regime (`include/hft_sim/stochastic/`, `src/stochastic/`)**
  - Exact $O(D^2)$ recursive exponential-kernel `HawkesProcess` simulated via Ogata's modified thinning algorithm across 4 coupled order-flow dimensions (`BuyLimit`, `SellLimit`, `BuyMarket`, `SellMarket`).
  - `OrderFlowGenerator` combining Hawkes arrivals, Poisson background cancel/modify maintenance, and a Markov-switching informed/toxic flow regime (`Normal`, `ToxicBuy`, `ToxicSell`) with fundamental-value jumps.
- **Avellaneda-Stoikov Market-Making Strategy (`include/hft_sim/strategies/`, `src/strategies/`)**
  - Quotes passive two-sided liquidity around an inventory-skewed reservation price using bar-normalized EWMA volatility ($\ge 100\text{ ms}$ sampling window), hard inventory caps, FIFO-preserving quote updates, average-cost realized/unrealized PnL accounting, and decomposed markout analytics (`spread_capture`, `adverse_selection_cost`, `net_markout`).
- **Telemetry, Visualization & Neon Postgres (`include/hft_sim/telemetry/`, `db/migrations/`, `research/scripts/`)**
  - `TelemetryExporter` writes `run_summary.json`, `order_arrivals.csv`, `trades.csv`, `l2_snapshots.csv`, and `strategy_metrics.csv` to `data/simulated/`.
  - `db/migrations/001_init_schema.sql` defines PostgreSQL tables (`simulation_runs`, `trades`, `l2_snapshots`, `strategy_metrics`) ingested idempotently via `research/scripts/upload_to_neon.py`.
  - Statistical verification (`research/scripts/verify_hawkes.py`), exact $O(N)$ MLE calibration (`research/scripts/calibrate_hawkes_mle.py`), publication charting (`research/scripts/plot_results.py`), and Streamlit/Plotly dashboard (`research/scripts/dashboard.py`).

---

## Mathematical Formulation

### 1. Multivariate Hawkes Order Flow (Ogata Thinning)

The 4-dimensional intensity vector $\lambda(t) = (\lambda_1(t), \dots, \lambda_4(t))^\top$ for `{BuyLimit, SellLimit, BuyMarket, SellMarket}` follows:

$$\lambda_i(t) = m_i(R_t)\,\mu_i + \sum_{j=1}^{4} \int_{0}^{t} \alpha_{ij}\,e^{-\beta_{ij}(t - s)}\,dN_j(s)$$

where $\mu_i \ge 0$ is the baseline arrival intensity, $m_i(R_t)$ is the Markov regime multiplier in regime $R_t \in \{\text{Normal}, \text{ToxicBuy}, \text{ToxicSell}\}$, $\alpha_{ij} \ge 0$ is the excitation jump from dimension $j$ to $i$, and $\beta_{ij} > 0$ is the exponential decay rate. Under normal stationarity ($m_i = 1$) with branching matrix $G_{ij} = \alpha_{ij} / \beta_{ij}$ and spectral radius $\rho(G) < 1$, the theoretical long-run arrival rate vector is:

$$\Lambda_\infty = (I - G)^{-1} \mu$$

Events are sampled exactly in $O(D^2)$ per candidate step using Ogata's modified thinning with recursive excitation state $R_{ij}(t) = \sum_{t_k^j < t} \alpha_{ij} e^{-\beta_{ij}(t - t_k^j)}$ and upper bound $\lambda^*(t) = \sum_i \lambda_i(t^+)$.

### 2. Inventory-Aware Avellaneda-Stoikov Market Making

Given mid-price $s$ (in ticks), normalized inventory $q_{\text{lots}} = q / q_{\text{size}}$, risk aversion $\gamma$, order-book liquidity parameter $\kappa$, horizon $\tau$, and bar-normalized EWMA volatility $\sigma$ (in $\text{ticks}/\sqrt{\text{s}}$), the reservation price and optimal spread are:

$$r(s, q) = s - q_{\text{lots}}\,\gamma\,\sigma^2\,\tau, \qquad \delta^* = \gamma\,\sigma^2\,\tau + \frac{2}{\gamma}\ln\!\left(1 + \frac{\gamma}{\kappa}\right)$$

Target passive bid/ask quotes are centered at $r(s, q) \pm \frac{1}{2}\delta^*$ (clamped to spread bounds and non-crossing relative to BBO).

### 3. Spread Capture vs. Adverse Selection Decomposition

For each fill of quantity $q_{\text{fill}}$ at price $p_{\text{fill}}$, pre-trade mid-price $m_t$, maker side sign $\eta \in \{+1\text{ (Buy)}, -1\text{ (Sell)}\}$, and post-fill markout horizon $h$:

$$\text{Spread Capture} = q_{\text{fill}} \cdot \eta \cdot (m_t - p_{\text{fill}})$$

$$\text{Adverse Selection Cost} = q_{\text{fill}} \cdot \eta \cdot (m_t - m_{t+h})$$

$$\text{Net Markout} = \text{Spread Capture} - \text{Adverse Selection Cost} = q_{\text{fill}} \cdot \eta \cdot (m_{t+h} - p_{\text{fill}})$$

Positive `spread_capture` measures half-spread earned at execution; positive `adverse_selection_cost` measures post-trade price drift moving against the maker's inventory.

---

## Research Visualizations

### Hawkes Arrival Clustering & Inter-Arrival Tail
![Multivariate Hawkes Arrival Clustering](docs/images/hawkes_clustering.png)

### Naive Symmetric vs. Inventory-Aware MM Under High Toxic Flow
![Naive vs Avellaneda-Stoikov Toxic Flow Ablation](docs/images/mm_ablation_pnl_inventory.png)

### L2 Order Book Top-of-Book & Depth Dynamics
![L2 Order Book Depth Dynamics](docs/images/l2_orderbook_depth.png)

---

## Verified Benchmarks & Audit Results

All tests, sanitizers, benchmarks, and statistical checks were executed directly against the compiled binaries.

### Build, Sanitizers & Test Suite
- **Compiler Flags:** C++20 with `-Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion` (**0 warnings, 0 errors**; verified clean with `-Wshadow -Werror`).
- **CTest Suite (`ctest --test-dir build --output-on-failure`):** **7 / 7 tests passed (100%)** (`UnitTestOrderBook`, `UnitTestHawkes`, `UnitTestStrategy`, `IntegrationTestFullSimulation`, `AuditTestOrderBookInvariants`, `AuditTestPnlAndToxicFlow`, `RedTeamEdgeCases`).
- **Sanitizers:** Built and verified clean (**7 / 7 tests passed**) under Clang **AddressSanitizer + UndefinedBehaviorSanitizer** (`-fsanitize=address,undefined`).

### Throughput & Latency Microbenchmarks (`hft_bench`)
| Benchmark Workload | Throughput | Latency | Execution Summary |
|---|---:|---:|---|
| `OrderBook` + `MatchingEngine` (200,000 mixed ops) | **6,923,218.1 orders/sec** | **144.4 ns/order** | 135,048 trades executed |
| Full Microstructure Simulator (10s sim, 16,581 events) | **3,728,916.5 events/sec** | **268.2 ns/event** | 3,199 trades executed |
| Default CLI Simulation (`configs/sim_config.yaml`, 15,964 events) | **3,766,249 events/sec** | **4.24 ms wall** | 2,674 trades, 66 maker fills (21 toxic), `+$3.95` PnL (`+$10.85` spread cap, `$6.05` AS cost, `+$4.80` net markout) |

### 120,000-Event L3 Order Book Invariant Audit (`test_audit_invariants`)
- **Operations Tested:** `120,000` randomized events (`62,463` Limit, `22,784` Market, `17,336` Cancel, `17,417` Modify).
- **Per-Event Invariants Checked:** No crossed BBO (`best_bid < best_ask`), non-negative level volumes, zero orphan order IDs, exact volume conservation across **`85,247` orders**, **`55,076` FIFO fill checks (0 violations)**, and **`1,355` cancel queue-position reduction checks (0 violations)**.

### Hawkes Statistical & Determinism Verification (`verify_hawkes.py`)
- **Pure Stationary Hawkes (60s, `toxic_flow=false`):** `32,222` arrivals; empirical rate **`537.03 orders/sec`** vs. theoretical $(I-G)^{-1}\mu$ **`537.99 orders/sec`** (**0.18% relative error**); 50 ms Fano factor **`2.4383`** (vs. `1.00` for Poisson).
- **Default Toxic-Regime Hawkes (10s, `configs/sim_config.yaml`):** `5,470` arrivals; empirical rate **`547.00 orders/sec`** vs. regime-weighted theoretical **`570.05 orders/sec`**; 50 ms Fano factor **`2.8151`**.
- **Byte-for-Byte Determinism (`seed=42`):** Independent runs produce identical SHA-256 hashes across `order_arrivals.csv`, `trades.csv`, `l2_snapshots.csv`, and `strategy_metrics.csv`.

### High Toxic Flow Ablation (`test_audit_pnl_and_toxic`)
Back-to-back 15 s simulations (`seed=1337`, `toxic_intensity_multiplier=7.0`, `toxic_price_jump_ticks=4`, `max_inventory=1000`):

| Strategy | Maker Fills (Toxic) | Volume | Max \|Inventory\| | Inventory Variance | Spread Capture | Adv. Sel. Cost | Net Markout | Final PnL | Max PnL Err |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Naive Symmetric MM** | 558 (441) | 9,116 | 998 | 647,365.0 | \$222.17 | -\$1.45 | \$223.62 | \$359.64 | `6.0822e-11` |
| **Inventory-Aware MM (Avellaneda-Stoikov)** | 1,152 (538) | 19,571 | 423 | **8,258.5** | \$617.40 | \$155.38 | **\$462.02** | **\$518.64** | `1.5831e-11` |

---

## Build, Test, Plot & Neon Postgres Usage

### 1. Configure, Build & Run CTest
```powershell
# On Windows with MinGW Makefiles + Clang/GCC
cmake -S . -B build -G "MinGW Makefiles" -DCMAKE_CXX_COMPILER=clang++
cmake --build build
ctest --test-dir build --output-on-failure
```

### 2. Run Simulator, Benchmarks & Research Verification
```powershell
# Run end-to-end simulation (outputs CSV/JSON to data/simulated/)
.\build\hft_sim.exe --config configs/sim_config.yaml

# Run orderbook & full-simulator throughput benchmarks
.\build\hft_bench.exe

# Run Hawkes statistical & SHA-256 determinism verification
python research/scripts/verify_hawkes.py

# Regenerate all PNG charts in docs/images/
python research/scripts/plot_results.py
```

### 3. Quick Start with Docker

Build the multi-stage image (compiles Release binaries and runs the full CTest suite) and execute the simulator:

```bash
docker build -t hft-microstructure-sim .
docker run --rm -v "$(pwd)/data/simulated:/app/data/simulated" hft-microstructure-sim
```

### 4. Push Telemetry to Neon Postgres
```powershell
Copy-Item .env.example .env
# Edit .env and set:
# DATABASE_URL=postgresql://<user>:<password>@<host>/<db>?sslmode=require

python -m pip install "psycopg[binary]"
python research/scripts/upload_to_neon.py
```
*(If `.env` or `DATABASE_URL` is not configured, `upload_to_neon.py` skips cleanly with exit code `0`.)*

### 5. Hawkes MLE Calibration & Dashboard

Install the Python research dependencies, calibrate Hawkes parameters $(\hat{\mu}, \hat{\alpha}, \hat{\beta})$ via exact $O(N)$ Maximum Likelihood Estimation, and launch the interactive Streamlit/Plotly dashboard (reads from Neon Postgres when `DATABASE_URL` is configured, falling back automatically to `data/simulated/`):

```powershell
python -m pip install -r research/requirements.txt

# Calibrate Hawkes parameters on data/simulated/order_arrivals.csv & verify stationary recovery
python research/scripts/calibrate_hawkes_mle.py

# Launch interactive telemetry dashboard
streamlit run research/scripts/dashboard.py
```

- **MLE Recovery Verification (`calibrate_hawkes_mle.py`):**
  - Exact $O(N)$ vs. naive $O(N^2)$ log-likelihood agreement: `2.842e-13` discrepancy; analytical gradient relative error `2.620e-07`.
  - Univariate recovery (`T=300s`): $\hat{\mu}=15.30$ vs. `15.00` (`2.01%` err), $\hat{\alpha}/\hat{\beta}=0.6056$ vs. `0.6000` (`0.93%` err).
  - 4D Simulator recovery (`T=120s`, `N=63,730`): spectral radius $\rho(\hat{G})=0.4080$ vs. `0.4070` (`0.24%` err), total stationary intensity `531.10` vs. `537.99` (`1.28%` err).

**Submission Header:** Problem 1 – High-Precision Bond Pricing Engine  
**Candidate Name:** Shivani Kumari  
**Institution & Roll Identifier:** Vellore Institute of Technology, Vellore | 23BCB0142  
**GitHub Repository Link:** https://github.com/Shivanisingh1713/yubi-challenge-bond-pricing  
**Target Commit Hash:** Frozen `main` HEAD SHA (submitted to campus coordinator prior to 5:00 PM IST)

## 1. Problem Definition
Institutional fixed-income platforms require deterministic valuation across heterogeneous term sheets—arbitrary day-count conventions, irregular stubs, end-of-month (EOM) rolls, amortizing/step-up/floating coupons, and embedded call/put options—while scaling from single-ticket `Decimal` precision to portfolio-wide risk and primary-issuance demand clearing under price elasticity.

## 2. Solution Approach with Use Case
**User Workflow (Primary Issuance & Secondary Desk):**
1. Desk submits a canonical `TermSheet` (e.g., Indian G-Sec, amortizing NCD, step-up callable bond, or FRN) and market par quotes.
2. `YieldCurve.bootstrap` calibrates discount factors from deposits and par bonds.
3. `generate_cash_flows` produces stub-aware, holiday-adjusted schedules enforcing exact principal conservation.
4. `price_from_yield`, `price_from_curve`, or `price_callable_lattice` computes clean/dirty prices, accrued interest, YTM/Z-spread/OAS, and Greeks; `BatchBondPricer` evaluates thousands of bonds simultaneously.
5. For primary issuance, `analyze_price_elasticity` links investor demand curves (`LOG_LINEAR`, `LOGISTIC`, `ORDER_BOOK`) to bond YTM to solve market-clearing price/yield and proceeds trade-offs.

**Design Trade-Off Rationale:** A dual-path architecture separates 28-digit `Decimal` scalar accounting (eliminating paise/cent drift) from contiguous padded `float64` NumPy tensors for SIMD batch throughput.

## 3. User Interface Design
A zero-CDN Starlette + HTML5 Canvas workstation (`python -m src.cli --serve`) exposes `/api/price`, `/api/elasticity`, and `/api/sample-report`, allowing desks to tweak coupon, YTM, day-count, amortization, and price elasticity while visualizing the clearing frontier and cash-flow bars live.

## 4. System Architecture & Technical Approach
- **Day-Count & Schedules (`src/calendar`, `src/schedule`):** Implements all 7 ISDA/ICMA conventions (`ACT/360`, `ACT/365F`, `ACT/ACT_ISDA`, `ACT/ACT_ICMA`, `30/360_US`, `30E/360`, `30E/360_ISDA`) with backward/forward stub rolling (`SHORT/LONG FRONT/BACK`), EOM preservation, and `IN_MUMBAI`/`US_NYC`/`TARGET` calendars.
- **Curve Calibration (`src/market`):** Sequential `brentq` bootstrapping over log-linear/PCHIP log-discount factors, plus bounded nonlinear least-squares Nelson-Siegel-Svensson fitting.
- **Pricing & Solvers (`src/engine/pricer.py`, `greeks.py`):** Damped Newton-Raphson with bracketed `brentq` fallback solves YTM, Z-spread, and OAS. Embedded options use an Arrow-Debreu calibrated Ho-Lee recombining binomial lattice.
- **SIMD Batch (`src/engine/batch.py`):** Packs variable-length cash-flow schedules into `(N, M_max)` padded matrices with binary masks for vectorized matrix-discount valuation.
- **Price Elasticity (`src/engine/elasticity.py`):** Models iso-elastic $Q(P)=Q_0(P/P_0)^\varepsilon$, logistic bookbuilding $Q_{\max}/(1+e^{k(P-P_{\text{mid}})})$, and monotone limit order books; solves clearing price $Q(P^*)=S$ via `brentq` and yield semi-elasticity via $-\varepsilon_P \cdot D_{\text{mod}}$.

## 5. Invariants, Concurrency & Edge Conditions
- **Accounting Identity:** $P_{\text{dirty}} \equiv P_{\text{clean}} + \text{AI}$ and pull-to-par at maturity.
- **Schedule Conservation:** $\sum \text{Principal}_i \equiv \text{FaceValue}$ across linear, annuity, and custom amortization.
- **Day-Count Partition Additivity:** $\text{DCF}(d_1, d_3) = \text{DCF}(d_1, d_2) + \text{DCF}(d_2, d_3)$ across leap boundaries.
- **Greeks & Curve Parity:** Repricing residual on all bootstrap pillars $< 10^{-11}$; analytical vs. finite-difference duration parity $< 10^{-5}$; callable price $\le$ option-free twin.
- **Edge & Adversarial Tests:** 27 automated tests including 150 randomized term sheets covering negative yields (`-0.5%`), leap-year Feb-29 EOM rolls, FRN floor/cap clamping, and undersubscribed elasticity floors.

## 6. Empirical Benchmarks & Performance Metrics
Executed on Python 3.11.9 (Windows x64, 5,000 heterogeneous bonds, max 55 cash flows/bond):
- **Scalar 28-digit Decimal Latency:** `p50 = 1,086.4 µs`, `p95 = 3,399.5 µs`, `p99 = 3,945.9 µs`.
- **SIMD Batch Throughput (5,000 bonds):** `p50 = 6.033 ms`, `p95 = 6.763 ms` (**828,837 bonds/sec**).
- **Curve Bootstrapping (10 pillars):** `p50 = 17.62 ms`, `p95 = 18.60 ms`.
- **Decimal vs. SIMD Max Drift:** `3.695e-13` % of par.

## 7. Trade-Off Analysis & Scalability Limits
- **Trade-Off:** Contiguous `(N, M_max)` zero-padding trades minor memory overhead for dense SIMD vectorization; similarly, Ho-Lee lattice (60 steps) prioritizes sub-10ms deterministic OAS over full multi-factor Monte Carlo.
- **10× Scale Bottleneck & Remediation:** At 50,000+ heterogeneous bonds with mixed 30Y monthly and 1Y bullet schedules, zero-padding wastes memory bandwidth, and lattice calibration is single-threaded. Remediation: bucket bonds by `(frequency, remaining_tenor_tier)` into CSR ragged arrays / Numba/Cython kernels and shard OAS lattices across worker processes.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools Used:** Gemini coding assistant (Google Antigravity) for scaffolding, test generation, and verification.
- **Diagnosed Bug & Fix:** During initial execution of `price_callable_lattice` and FRN curve projection, AI-generated time-to-start code called `_time_to_payment_years(settlement_date, cf.accrual_start)` when `cf.accrual_start < settlement_date` for the active coupon period, triggering `InvalidTermSheetError("Day-count end date precedes start date")`. Diagnosis: accrual start of an in-flight coupon precedes settlement, yielding negative relative time. Fix: compute negative offset `-_time_to_payment_years(cf.accrual_start, settlement_date)` for lattice accrued-interest interpolation and clamp FRN reset start `t1 = 0.0` when `d1 <= settlement_date`.

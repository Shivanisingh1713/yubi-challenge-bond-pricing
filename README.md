# Yubi Engineering Campus Challenge — Problem 1: High-Precision Bond Pricing Engine

A deterministic, high-throughput fixed-income pricing, curve calibration, risk analytics, and primary-issuance **price elasticity of demand** engine built for Yubi's institutional debt ecosystem.

## Architectural Execution Flow

```
  TermSheet (Pydantic v2) ──► Calendar & Day-Count (Decimal / 7 ISDA+ICMA rules)
           │                                  │
           ▼                                  ▼
  Schedule Generator ◄──── Market Benchmarks ─► YieldCurve Bootstrapper + NSS
   (Stubs, EOM, Amort,       (Deposits +        (Log-linear / PCHIP DF(t) with
    Step-Up, FRN, Calls)      Par Bonds)         exact par repricing < 1e-11)
           │                                  │
           ├──────────────┬───────────────────┴──────────────┐
           ▼              ▼                                  ▼
   Scalar Decimal    SIMD BatchBondPricer             Ho-Lee Binomial Lattice
   Pricer (28-digit) (Contiguous Padded Tensor)       (Callable/Puttable + OAS)
           │              │                                  │
           └──────────────┴──────────┬───────────────────────┘
                                     ▼
            Greeks (MacDur, ModDur, EffDur, Convexity, DV01, KRDs)
                                     │
                                     ▼
            Price Elasticity Engine (Log-Linear / Logistic / Order-Book)
            ──► Market-Clearing Price, Implied YTM, Proceeds Frontier
```

## Repository Structure

```
yubi-challenge-bond-pricing/
├── README.md          # Architectural flow and one-command execution instructions
├── SUBMISSION.md      # Technical engineering write-up (<= 800 words)
├── Dockerfile         # Reproducible Python 3.11 container image with pinned deps
├── pyproject.toml     # Pinned project metadata
├── requirements.txt   # Strict dependency lockfile
├── Makefile           # make run / test / ui / docker-run
├── src/
│   ├── domain/        # Enums, Pydantic v2 TermSheet/CashFlow/Elasticity models, typed errors
│   ├── calendar/      # Holiday calendars (IN_MUMBAI, US_NYC, TARGET), EOM, 7 day-count rules
│   ├── schedule/      # Stub-aware coupon, step-up, FRN, and amortizing schedule builder
│   ├── market/        # Sequential par-curve bootstrapper & Nelson-Siegel-Svensson fitter
│   ├── engine/        # Decimal/Float64 pricer, YTM/Z-spread/OAS, Greeks, SIMD batch, Elasticity
│   ├── ui/            # Starlette REST API & self-contained Canvas dashboard
│   ├── benchmark.py   # Latency (p50/p95/p99), throughput, and Decimal-parity benchmarks
│   └── cli.py         # End-to-end one-command evaluation runner
└── tests/             # Unit, edge-case, UI integration, and randomized invariant suites
```

## One-Command Execution Routine

### Option 1: Docker (Fully Isolated, Recommended)
```bash
docker build -t yubi-bond-pricing . && docker run --rm yubi-bond-pricing
```

### Option 2: Make
```bash
make run
```

### Option 3: Direct Python (Pinned Local Environment)
```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m src.cli
```

### Launch Interactive Workstation UI (Optional)
```bash
python -m src.cli --serve --host 127.0.0.1 --port 8080
```
Then open `http://127.0.0.1:8080` to inspect live bond pricing, cash-flow schedules, and the price-demand elasticity clearing frontier.

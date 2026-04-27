"""
EconFormer Configuration
========================
All hyperparameters live here. Centralizing config is production hygiene —
changing one number shouldn't require hunting through 10 files.

Economic theory encoded here:
- Which variables we model (the "vocabulary" of the economy)
- Their known causal relationships (our structural prior)
- The business cycle frequencies we want to capture
"""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple
import numpy as np


# ─────────────────────────────────────────────
# Economic Variables: the "tokens" of our model
# ─────────────────────────────────────────────
# Each variable is a "word" in the language of macroeconomics.
# The model learns how these words relate to each other over time.

ECONOMIC_VARIABLES = [
    "gdp_growth",        # Real GDP growth rate (%)
    "cpi_inflation",     # Consumer Price Index YoY (%)
    "core_inflation",    # CPI ex food & energy — the Fed's preferred signal
    "unemployment",      # Unemployment rate (%)
    "fed_funds_rate",    # Federal Funds Rate — the Fed's primary policy tool
    "10yr_treasury",     # 10-year Treasury yield — the "risk-free rate"
    "yield_spread",      # 10yr - 2yr spread — recession predictor
    "sp500_returns",     # S&P 500 monthly returns (%)
    "credit_spread",     # Investment grade spread over Treasuries
    "m2_growth",         # M2 money supply growth — monetarist signal
    "pmi",               # Purchasing Managers Index — leading indicator
    "consumer_confidence", # Conference Board Consumer Confidence
    "housing_starts",    # New residential construction — credit cycle signal
    "trade_balance",     # Exports minus imports ($ billions)
    "dollar_index",      # DXY — global dollar demand
]

N_VARIABLES = len(ECONOMIC_VARIABLES)

# Variable index lookup — used throughout the codebase
VAR_IDX = {name: i for i, name in enumerate(ECONOMIC_VARIABLES)}


# ─────────────────────────────────────────────────────────────────────────
# Economic Prior Matrix: the structural heart of EconFormer's innovation
# ─────────────────────────────────────────────────────────────────────────
#
# This matrix encodes KNOWN economic relationships as a prior for attention.
# Entry [i, j] = how strongly variable j causally influences variable i.
#
# Sources:
#   - Phillips Curve: unemployment → inflation (negative)
#   - Taylor Rule: (inflation + unemployment) → fed_funds_rate
#   - Fisher Effect: inflation → nominal yields
#   - Yield Curve: spread → future GDP (leading indicator)
#   - Tobin's Q: equity returns → investment → GDP
#
# Crucially: this is an INITIALIZATION, not a hard constraint.
# The model learns to update these priors from data.
# This is the difference between econometrics (fixed theory) and
# EconFormer (theory-grounded learning).

def build_economic_prior_matrix() -> np.ndarray:
    """
    Returns an (N_VARIABLES x N_VARIABLES) matrix of prior causal strengths.
    Values in [-1, 1]. Positive = same-direction causation. Negative = inverse.
    Zero = no known prior relationship.
    """
    n = N_VARIABLES
    P = np.zeros((n, n), dtype=np.float32)

    def set_prior(cause: str, effect: str, strength: float):
        P[VAR_IDX[effect], VAR_IDX[cause]] = strength

    # ── Phillips Curve ─────────────────────────────────────────
    # High unemployment → lower inflation (workers have less bargaining power)
    set_prior("unemployment",   "cpi_inflation",   -0.6)
    set_prior("unemployment",   "core_inflation",  -0.5)

    # ── Taylor Rule ────────────────────────────────────────────
    # Fed raises rates when inflation rises above target
    set_prior("cpi_inflation",  "fed_funds_rate",   0.8)
    set_prior("core_inflation", "fed_funds_rate",   0.9)  # Core matters more to Fed
    # Fed lowers rates when unemployment rises (dual mandate)
    set_prior("unemployment",   "fed_funds_rate",  -0.5)

    # ── Fisher Effect ──────────────────────────────────────────
    # Nominal yields = real rate + expected inflation
    set_prior("cpi_inflation",  "10yr_treasury",    0.7)
    set_prior("fed_funds_rate", "10yr_treasury",    0.6)  # Short rate anchors long rate

    # ── Yield Curve as Leading Indicator ───────────────────────
    # Inverted yield curve predicts recession 12-18 months out
    set_prior("yield_spread",   "gdp_growth",       0.5)
    set_prior("10yr_treasury",  "yield_spread",     0.8)
    set_prior("fed_funds_rate", "yield_spread",    -0.7)  # Rate hikes flatten curve

    # ── Monetary Transmission ──────────────────────────────────
    # Money supply growth eventually feeds inflation (Quantity Theory)
    set_prior("m2_growth",      "cpi_inflation",    0.4)
    set_prior("m2_growth",      "gdp_growth",       0.3)

    # ── Credit Channel ─────────────────────────────────────────
    # Wider credit spreads signal stress → lower growth
    set_prior("credit_spread",  "gdp_growth",      -0.5)
    set_prior("fed_funds_rate", "credit_spread",    0.3)

    # ── Asset Price Channel ────────────────────────────────────
    # Strong equity returns → wealth effect → consumption → GDP
    set_prior("sp500_returns",  "gdp_growth",       0.3)
    set_prior("sp500_returns",  "consumer_confidence", 0.5)

    # ── Housing / Credit Cycle ─────────────────────────────────
    set_prior("fed_funds_rate", "housing_starts",  -0.6)
    set_prior("housing_starts", "gdp_growth",       0.4)

    # ── Global Dollar Effects ──────────────────────────────────
    # Stronger dollar → worse trade balance (exports more expensive)
    set_prior("dollar_index",   "trade_balance",   -0.5)
    # Fed rate hikes attract capital → stronger dollar
    set_prior("fed_funds_rate", "dollar_index",     0.5)

    # ── Leading Indicators ─────────────────────────────────────
    set_prior("pmi",            "gdp_growth",       0.6)
    set_prior("consumer_confidence", "gdp_growth",  0.4)

    return P


ECONOMIC_PRIOR = build_economic_prior_matrix()


# ─────────────────────────────────────────────
# Model Architecture Hyperparameters
# ─────────────────────────────────────────────

@dataclass
class ModelConfig:
    # Sequence length: how many time steps (months) the model sees at once
    # 60 months = 5 years of economic history
    seq_len: int = 60

    # Number of economic variables modeled simultaneously
    n_variables: int = N_VARIABLES

    # Embedding dimension: the size of our internal representation
    # Each time step's worth of economic data gets projected to d_model dimensions
    d_model: int = 256

    # Number of attention heads in Multi-Head Attention
    # Each head can learn to attend to different economic relationships
    n_heads: int = 8

    # Number of transformer layers (depth of the model)
    n_layers: int = 6

    # Feed-forward network inner dimension (typically 4x d_model)
    d_ff: int = 1024

    # Dropout rate — prevents overfitting
    dropout_rate: float = 0.1

    # Quantization bins for tokenizing continuous economic variables
    # Instead of raw floats, we map values to discrete bins (like word tokens)
    n_bins: int = 64

    # Number of economic "regimes" the model learns to identify
    # e.g., expansion, stagflation, deflationary bust, recovery
    n_regimes: int = 8

    # Weight on the economic coherence loss (see training/losses.py)
    # This penalizes predictions that violate economic logic
    coherence_loss_weight: float = 0.1

    # Weight on the economic prior in attention (0 = ignore prior, 1 = use only prior)
    prior_weight_init: float = 0.3


@dataclass
class TrainingConfig:
    batch_size: int = 32
    learning_rate: float = 1e-4
    warmup_steps: int = 1000
    max_steps: int = 50000
    grad_clip: float = 1.0
    weight_decay: float = 0.01

    # Mixed precision: use float16 for forward pass speed on GPU/Metal
    use_mixed_precision: bool = True

    # Save checkpoint every N steps
    checkpoint_every: int = 500
    checkpoint_dir: str = "./checkpoints"

    # Log metrics every N steps
    log_every: int = 50


@dataclass
class DataConfig:
    # FRED API key — free at https://fred.stlouisfed.org/docs/api/api_key.html
    fred_api_key: str = "YOUR_FRED_API_KEY"

    # Date range for training data
    start_date: str = "1970-01-01"  # Captures oil shocks, stagflation, Volcker shock
    end_date: str = "2024-12-31"

    # Train/val/test split (chronological — never shuffle time series!)
    train_frac: float = 0.7
    val_frac: float = 0.15
    # test_frac = 1 - train_frac - val_frac = 0.15

    # Stride for sliding window dataset creation
    stride: int = 1


# ─────────────────────────────────────────────
# Business Cycle Frequencies
# ─────────────────────────────────────────────
# Economic data has known periodicities. We encode these into
# our positional embeddings so the model knows "this is month 3
# of the business cycle" vs "this is month 36."
#
# Kitchin cycle:  ~40 months  (inventory cycle)
# Juglar cycle:   ~9 years    (investment cycle)
# Kuznets cycle:  ~18 years   (construction/demographic)
# Kondratiev:     ~50 years   (technological paradigm shifts)

BUSINESS_CYCLE_PERIODS = [3, 6, 12, 24, 40, 60, 108]  # in months


# Global config instances
MODEL_CFG = ModelConfig()
TRAIN_CFG = TrainingConfig()
DATA_CFG = DataConfig()

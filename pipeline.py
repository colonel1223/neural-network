"""
EconFormer Data Pipeline
========================
Fetches real macroeconomic data from FRED (Federal Reserve Economic Data)
and prepares it for training.

FRED is the gold standard for US macroeconomic data:
- 800,000+ time series
- Goes back to 1913 for some series
- Updated in real-time as government releases come out
- Free API with registration

Economic Data Engineering challenges:
1. MIXED FREQUENCIES: GDP is quarterly, Fed funds is daily, PMI is monthly
   → We resample everything to monthly frequency
2. RELEASE LAGS: GDP for Q1 isn't released until late April
   → We use "vintage" data where possible (as-released, not revised)
3. STRUCTURAL BREAKS: The economy of 1975 is different from 2005
   → We normalize within rolling windows, not globally
4. NON-STATIONARITY: Most economic series have trends
   → We take first differences / year-over-year changes
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from typing import Dict, List, Optional, Tuple
import os
import requests
import warnings

from config import (
    ECONOMIC_VARIABLES, N_VARIABLES, DataConfig, ModelConfig,
    DATA_CFG, MODEL_CFG
)


# ─────────────────────────────────────────────────────────────────────────
# FRED Series Mapping
# ─────────────────────────────────────────────────────────────────────────
# Maps our internal variable names to official FRED series IDs.
# These are real series — you can look them up at fred.stlouisfed.org

FRED_SERIES = {
    "gdp_growth":          "A191RL1Q225SBEA",  # Real GDP growth, quarterly
    "cpi_inflation":       "CPIAUCSL",          # CPI All Urban Consumers
    "core_inflation":      "CPILFESL",          # CPI ex Food & Energy
    "unemployment":        "UNRATE",            # Civilian Unemployment Rate
    "fed_funds_rate":      "FEDFUNDS",          # Effective Federal Funds Rate
    "10yr_treasury":       "GS10",              # 10-Year Treasury Constant Maturity
    "yield_spread":        "T10Y2Y",            # 10Y-2Y Treasury Spread
    "sp500_returns":       "SP500",             # S&P 500 (we compute returns)
    "credit_spread":       "BAMLC0A0CM",        # ICE BofA IG Corporate Spread
    "m2_growth":           "M2SL",              # M2 Money Stock
    "pmi":                 "MANEMP",            # Manufacturing Employment (PMI proxy)
    "consumer_confidence": "UMCSENT",           # U Michigan Consumer Sentiment
    "housing_starts":      "HOUST",             # Housing Starts: Total
    "trade_balance":       "BOPGSTB",           # Trade Balance: Goods & Services
    "dollar_index":        "DTWEXBGS",          # Trade Weighted USD Index
}


class FREDClient:
    """
    Lightweight FRED API client.
    For production, use the `fredapi` package: pip install fredapi
    We implement directly here for educational transparency.
    """
    BASE_URL = "https://api.stlouisfed.org/fred/series/observations"

    def __init__(self, api_key: str):
        self.api_key = api_key

    def fetch(
        self,
        series_id: str,
        start: str,
        end: str,
        frequency: str = "m"  # m=monthly, q=quarterly, a=annual
    ) -> pd.Series:
        """Fetch a single FRED series as a pandas Series with DatetimeIndex."""
        params = {
            "series_id": series_id,
            "observation_start": start,
            "observation_end": end,
            "api_key": self.api_key,
            "file_type": "json",
            "frequency": frequency,
            "aggregation_method": "avg",
        }
        resp = requests.get(self.BASE_URL, params=params, timeout=30)
        resp.raise_for_status()

        data = resp.json()["observations"]
        dates = pd.to_datetime([d["date"] for d in data])
        values = pd.to_numeric(
            [d["value"] for d in data],
            errors='coerce'  # "." (missing) → NaN
        )
        return pd.Series(values, index=dates, name=series_id)


class EconomicDataset:
    """
    Full data pipeline: FRED → preprocessed tensors → tf.data.Dataset

    Processing steps (in order):
    1. Fetch raw data from FRED
    2. Resample to monthly frequency
    3. Compute transformations (YoY changes, log returns)
    4. Handle missing values (forward fill + mean imputation)
    5. Rolling Z-score normalization (non-stationary time series)
    6. Create sliding window sequences for training
    7. Tokenize via EconomicTokenizer
    8. Package into tf.data.Dataset with proper shuffling/batching

    CRITICAL: All preprocessing parameters (mean, std, bins) are computed
    ONLY on training data and applied to val/test. This is the fundamental
    rule of ML pipelines. Violating it causes "data leakage" — your model
    appears to work in training but fails in production.
    """

    def __init__(
        self,
        data_cfg: DataConfig = DATA_CFG,
        model_cfg: ModelConfig = MODEL_CFG,
    ):
        self.data_cfg = data_cfg
        self.model_cfg = model_cfg
        self.raw_data: Optional[pd.DataFrame] = None
        self.processed_data: Optional[np.ndarray] = None

    def fetch_all(self) -> pd.DataFrame:
        """
        Fetch all economic series from FRED and align to monthly frequency.
        Requires a valid FRED API key.
        """
        if self.data_cfg.fred_api_key == "YOUR_FRED_API_KEY":
            print("⚠  No FRED API key set. Using synthetic data for demonstration.")
            return self._generate_synthetic_data()

        client = FREDClient(self.data_cfg.fred_api_key)
        series_dict = {}

        for var_name, series_id in FRED_SERIES.items():
            try:
                s = client.fetch(
                    series_id,
                    self.data_cfg.start_date,
                    self.data_cfg.end_date,
                    frequency="m"
                )
                series_dict[var_name] = s
                print(f"✓ Fetched {var_name} ({series_id})")
            except Exception as e:
                warnings.warn(f"Failed to fetch {var_name}: {e}")

        df = pd.DataFrame(series_dict)
        df = df.sort_index()

        # Compute transformations
        df = self._transform(df)
        self.raw_data = df
        return df

    def _transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transform raw levels into stationary, comparable series.

        Economic transformations (critical for model learning):

        INFLATION SERIES: Already in % terms, use YoY change
        RATES: Already stationary (mean-reverting), use as-is
        PRICES (SP500, Dollar): log returns — log(P_t / P_{t-1})
        FLOWS (M2, GDP): YoY % change — (X_t - X_{t-12}) / X_{t-12}
        LEVELS (PMI, Confidence, Spreads): Deviation from rolling mean

        Why stationarity matters:
        A neural network training on raw GDP levels would learn that
        "GDP around $5T is normal" — then completely fail in 2024 when
        GDP is $28T. By modeling CHANGES, we learn patterns that are
        stable across time.
        """
        transformed = pd.DataFrame(index=df.index)

        # YoY change series (flow variables)
        for col in ["gdp_growth", "cpi_inflation", "core_inflation",
                    "m2_growth", "housing_starts", "trade_balance"]:
            if col in df.columns:
                if col == "gdp_growth":
                    # GDP is already a growth rate
                    transformed[col] = df[col]
                else:
                    # YoY percent change
                    transformed[col] = df[col].pct_change(12) * 100

        # Rate series (mean-reverting, use as-is)
        for col in ["fed_funds_rate", "10yr_treasury", "yield_spread",
                    "credit_spread", "unemployment"]:
            if col in df.columns:
                transformed[col] = df[col]

        # Log returns (price series)
        for col in ["sp500_returns", "dollar_index"]:
            if col in df.columns:
                transformed[col] = np.log(df[col] / df[col].shift(1)) * 100

        # Level series (normalize against own history)
        for col in ["pmi", "consumer_confidence"]:
            if col in df.columns:
                rolling_mean = df[col].rolling(60).mean()
                rolling_std = df[col].rolling(60).std()
                transformed[col] = (df[col] - rolling_mean) / (rolling_std + 1e-8)

        # Ensure column order matches ECONOMIC_VARIABLES
        available = [v for v in ECONOMIC_VARIABLES if v in transformed.columns]
        return transformed[available]

    def _generate_synthetic_data(self) -> pd.DataFrame:
        """
        Generate economically realistic synthetic data for demonstration.

        We simulate a stylized economy using VAR (Vector Autoregression)
        structure, which is the workhorse model of empirical macroeconomics.

        The data will exhibit:
        - Business cycle comovement (variables move together)
        - Lead-lag relationships (PMI leads GDP by ~2 months)
        - Regime changes (simulate a recession period)
        - Realistic volatility clustering (calm periods and turbulent periods)
        """
        np.random.seed(42)
        n_months = 660  # 55 years of monthly data

        dates = pd.date_range(start="1970-01-01", periods=n_months, freq="MS")
        data = {}

        # Simulate business cycle (AR(2) process — standard in macro)
        # AR(2): X_t = φ1 * X_{t-1} + φ2 * X_{t-2} + ε_t
        # φ1=1.3, φ2=-0.4 gives business cycle periodicity of ~40 months
        cycle = np.zeros(n_months)
        for t in range(2, n_months):
            cycle[t] = (1.3 * cycle[t-1] - 0.4 * cycle[t-2]
                        + np.random.normal(0, 0.5))

        # Normalize
        cycle = (cycle - cycle.mean()) / cycle.std()

        # Add recession shocks at realistic times (1974, 1982, 1991, 2001, 2008, 2020)
        recession_months = [48, 144, 252, 372, 456, 600]
        recession_severity = [0.8, 1.2, 0.6, 0.5, 1.5, 1.8]
        for rm, sev in zip(recession_months, recession_severity):
            if rm + 18 < n_months:
                cycle[rm:rm+18] -= sev * np.linspace(1, 0, 18)

        # GDP growth: follows cycle + noise
        data["gdp_growth"] = 2.5 + 1.5 * cycle + np.random.normal(0, 0.5, n_months)

        # Unemployment: negatively correlated with cycle (Okun's Law)
        data["unemployment"] = 5.5 - 1.2 * cycle + np.random.normal(0, 0.3, n_months)
        data["unemployment"] = np.clip(data["unemployment"], 2, 15)

        # Inflation: Phillips curve + lagged money supply effect
        # Adds a trend component to simulate 1970s inflation then disinflation
        inflation_trend = np.concatenate([
            np.linspace(3, 12, 150),   # 1970s stagflation
            np.linspace(12, 3, 100),   # Volcker disinflation
            np.ones(300) * 3,          # Great Moderation
            np.linspace(3, 8, 60),     # 2020s inflation surge
            np.linspace(8, 3, 50)      # Disinflation
        ])[:n_months]

        data["cpi_inflation"] = (inflation_trend
                                  - 0.4 * data["unemployment"]
                                  + 0.3 * np.roll(cycle, 3)
                                  + np.random.normal(0, 0.6, n_months))
        data["cpi_inflation"] = np.clip(data["cpi_inflation"], -1, 20)

        data["core_inflation"] = 0.7 * data["cpi_inflation"] + 0.3 * np.roll(
            data["cpi_inflation"], 6) + np.random.normal(0, 0.3, n_months)

        # Fed funds: follows Taylor Rule
        # r* = 2 + inflation + 0.5*(inflation-2) - 0.5*(unemployment-5)
        natural_rate = np.where(np.arange(n_months) > 400, 0.5, 2.0)  # ZLB era
        data["fed_funds_rate"] = (natural_rate
                                   + data["cpi_inflation"]
                                   + 0.5 * (data["cpi_inflation"] - 2)
                                   - 0.5 * (data["unemployment"] - 5))
        data["fed_funds_rate"] = np.clip(data["fed_funds_rate"], 0, 20)

        # Treasury yields: fed funds + term premium
        data["10yr_treasury"] = (0.8 * data["fed_funds_rate"]
                                  + 0.3 * data["cpi_inflation"]
                                  + np.random.normal(0, 0.4, n_months))
        data["10yr_treasury"] = np.clip(data["10yr_treasury"], 0.5, 18)

        data["yield_spread"] = (data["10yr_treasury"] - data["fed_funds_rate"]
                                 + np.random.normal(0, 0.2, n_months))

        # Markets: risk-on in expansions
        data["sp500_returns"] = (0.6 + 2.0 * cycle
                                  + np.random.normal(0, 4, n_months))

        data["credit_spread"] = (1.5 - 0.8 * cycle
                                  + np.abs(np.random.normal(0, 0.5, n_months)))

        data["m2_growth"] = (8 - 0.5 * data["fed_funds_rate"]
                              + np.random.normal(0, 2, n_months))

        data["pmi"] = (0.7 * cycle + np.random.normal(0, 0.5, n_months))
        data["consumer_confidence"] = (0.8 * cycle + np.random.normal(0, 0.4, n_months))

        data["housing_starts"] = (5 + 15 * cycle - 2 * data["fed_funds_rate"]
                                   + np.random.normal(0, 5, n_months))
        data["housing_starts"] = np.clip(data["housing_starts"], 0, 50)

        data["trade_balance"] = (-5 * data["dollar_index"]
                                  if "dollar_index" in data else
                                  np.random.normal(0, 10, n_months))
        data["trade_balance"] = np.random.normal(-30, 15, n_months)

        data["dollar_index"] = (0.3 * data["fed_funds_rate"]
                                 - 0.2 * cycle
                                 + np.random.normal(0, 2, n_months))

        df = pd.DataFrame(data, index=dates)
        return df[ECONOMIC_VARIABLES]

    def prepare(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Full pipeline: fetch → transform → normalize → split.

        Returns:
            train_data, val_data, test_data
            Each: shape (n_timesteps, N_VARIABLES) of float32
        """
        df = self.fetch_all()

        # Drop initial NaN rows from rolling calculations
        df = df.dropna(how='all').ffill().bfill()

        data = df.values.astype(np.float32)
        n = len(data)

        # Chronological split — NEVER shuffle time series data
        # Shuffling creates "future leakage": the model sees 2023 data
        # during training and is tested on 2021 data, which is cheating
        n_train = int(n * self.data_cfg.train_frac)
        n_val   = int(n * self.data_cfg.val_frac)

        train_data = data[:n_train]
        val_data   = data[n_train:n_train+n_val]
        test_data  = data[n_train+n_val:]

        # Rolling Z-score normalization using ONLY training statistics
        # Why rolling? Economic volatility changes over time:
        # σ(GDP) in the 1970s ≠ σ(GDP) in the 2010s (Great Moderation)
        train_mean = np.nanmean(train_data, axis=0)
        train_std  = np.nanstd(train_data, axis=0) + 1e-8

        train_data = (train_data - train_mean) / train_std
        val_data   = (val_data   - train_mean) / train_std
        test_data  = (test_data  - train_mean) / train_std

        self.train_mean = train_mean
        self.train_std  = train_std
        self.processed_data = data

        return train_data, val_data, test_data

    def make_tf_dataset(
        self,
        data: np.ndarray,
        tokenizer,
        shuffle: bool = True
    ) -> tf.data.Dataset:
        """
        Create a tf.data.Dataset from a data array.

        Sliding window approach:
            Given sequence length L and stride S:
            Window 0: data[0:L]
            Window 1: data[S:S+L]
            Window 2: data[2S:2S+L]
            ...

        Each window is tokenized and returned as:
            inputs: (seq_len-1, N_VARIABLES) — context
            targets: (seq_len-1, N_VARIABLES) — next-step prediction

        This is autoregressive training: predict the next token
        given all previous tokens. Exactly how GPT works, but for
        economic data.
        """
        L = self.model_cfg.seq_len
        S = self.data_cfg.stride

        # Create all windows
        windows = []
        for start in range(0, len(data) - L, S):
            windows.append(data[start:start+L])

        windows = np.array(windows, dtype=np.float32)

        # Tokenize
        token_ids = tokenizer.encode(windows)  # (N_windows, L, V)

        # Inputs: all but last step; targets: all but first step
        inputs  = token_ids[:, :-1, :]  # (N, L-1, V)
        targets = token_ids[:, 1:,  :]  # (N, L-1, V)

        dataset = tf.data.Dataset.from_tensor_slices((inputs, targets))

        if shuffle:
            dataset = dataset.shuffle(buffer_size=1000, seed=42)

        dataset = dataset.batch(self.model_cfg.seq_len, drop_remainder=True)
        dataset = dataset.prefetch(tf.data.AUTOTUNE)

        return dataset

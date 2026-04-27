"""
EconFormer: Full Model
======================
The complete architecture, assembling all components.

EconFormer is a decoder-only transformer (like GPT) that:
1. Takes a sequence of economic variable tokens
2. Predicts the next time step for ALL variables simultaneously
3. Produces regime classifications as an auxiliary output
4. Can generate economic scenarios autoregressively

The decoder-only design (vs encoder-decoder) is appropriate because:
- We're doing time series forecasting: given t-1 steps, predict step t
- We don't have a separate "source" and "target" language
- The causal mask prevents future information leakage

Model flow:
    token_ids (batch, seq_len, N_VARIABLES)
        → VariableEmbedding   → (batch, seq_len, d_model)
        → EconomicPositionalEncoding → same shape
        → N × EconFormerBlock → (batch, seq_len, d_model)
        → LayerNorm
        → Head: predict next tokens for all N_VARIABLES
"""

import tensorflow as tf
import numpy as np
from typing import Dict, List, Optional, Tuple

from config import ModelConfig, MODEL_CFG, N_VARIABLES, ECONOMIC_VARIABLES
from model.layers import (
    VariableEmbedding,
    EconomicPositionalEncoding,
    EconFormerBlock,
    make_causal_mask
)


class EconFormer(tf.keras.Model):
    """
    EconFormer: Economics Language Model

    Parameters:
        tokenizer: EconomicTokenizer instance (needed for vocab sizes)
        cfg:       ModelConfig

    This is a production-grade model class because:
    - Inherits from tf.keras.Model: full TF ecosystem compatibility
    - Supports @tf.function compilation for speed
    - Supports mixed precision training
    - Has interpretability hooks (attention maps, regime detection)
    - Has save/load functionality
    - Implements proper initialization

    Parameter count (default config):
        Embeddings:  ~8M  (total_vocab × d_model + N_VAR × d_model)
        Attention:   ~50M  (6 layers × 4 × d_model²)
        FFN:         ~50M  (6 layers × 2 × d_model × d_ff)
        Regime:      ~1M
        Output head: ~2M
        Total:       ~111M parameters

    Context: GPT-3 has 175B parameters. EconFormer at 111M is
    deliberately small — economic time series data is scarce
    (50 years × 12 months = 600 observations).
    Bigger models would overfit catastrophically.
    """

    def __init__(
        self,
        tokenizer,
        cfg: ModelConfig = MODEL_CFG,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.cfg = cfg
        self.tokenizer = tokenizer

        # ── Embedding Layer ───────────────────────────────────────────
        self.embedding = VariableEmbedding(tokenizer, cfg, name="embedding")

        # ── Positional Encoding ───────────────────────────────────────
        self.pos_encoding = EconomicPositionalEncoding(cfg, name="pos_encoding")

        # ── Transformer Blocks ─────────────────────────────────────────
        # Stack of n_layers transformer blocks
        # Each adds depth: lower layers learn local patterns (monthly relationships)
        # Higher layers learn global patterns (multi-year regime dynamics)
        self.blocks = [
            EconFormerBlock(cfg, name=f"block_{i}")
            for i in range(cfg.n_layers)
        ]

        # ── Output Layer Norm ─────────────────────────────────────────
        self.final_ln = tf.keras.layers.LayerNormalization(
            epsilon=1e-6, name="final_ln"
        )

        # ── Prediction Heads ──────────────────────────────────────────
        # One head per economic variable: predict next token distribution
        # Each head maps d_model → vocab_size_per_var (n_bins + special_tokens)
        self.prediction_heads = [
            tf.keras.layers.Dense(
                tokenizer.vocab_size_per_var,
                name=f"head_{var}"
            )
            for var in ECONOMIC_VARIABLES
        ]

        # ── Regime Classification Head ─────────────────────────────────
        # Final-layer aggregate regime classification
        self.regime_head = tf.keras.layers.Dense(
            cfg.n_regimes,
            activation="softmax",
            name="regime_head"
        )

        # ── Economic Forecast Head ─────────────────────────────────────
        # Direct continuous value prediction (in addition to token prediction)
        # This gives us BOTH a distribution (from token head) AND a point estimate
        # Point estimate is useful for real-time applications
        self.forecast_head = tf.keras.layers.Dense(
            N_VARIABLES,
            name="forecast_head"
        )

        # Input dropout
        self.input_dropout = tf.keras.layers.Dropout(cfg.dropout_rate)

    @tf.function
    def call(
        self,
        token_ids: tf.Tensor,
        training: bool = False
    ) -> Dict[str, tf.Tensor]:
        """
        Forward pass of EconFormer.

        Args:
            token_ids: (batch, seq_len, N_VARIABLES) int32
            training:  bool — controls dropout

        Returns dict with keys:
            'logits':       (batch, seq_len, N_VARIABLES, vocab_size_per_var)
                            Raw unnormalized predictions for each variable's tokens
            'regime_probs': (batch, seq_len, n_regimes)
                            Soft regime assignment probabilities
            'forecast':     (batch, seq_len, N_VARIABLES)
                            Continuous value forecasts
            'attn_weights': list of (batch, heads, seq, seq)
                            Attention maps from each layer (for interpretability)
        """
        seq_len = tf.shape(token_ids)[1]

        # ── Causal Mask ───────────────────────────────────────────────
        mask = make_causal_mask(seq_len)

        # ── Embed Tokens ──────────────────────────────────────────────
        x = self.embedding(token_ids, training=training)
        x = self.pos_encoding(x)
        x = self.input_dropout(x, training=training)

        # ── Transformer Blocks ────────────────────────────────────────
        all_attn_weights = []
        all_regime_probs = []

        for block in self.blocks:
            x, attn_w, regime_p = block(x, mask=mask, training=training)
            all_attn_weights.append(attn_w)
            all_regime_probs.append(regime_p)

        # ── Final Normalization ───────────────────────────────────────
        x = self.final_ln(x)  # (batch, seq_len, d_model)

        # ── Per-Variable Prediction Heads ─────────────────────────────
        # Each variable gets its own output head
        # This allows each variable to have independent output statistics
        logits_per_var = []
        for i, head in enumerate(self.prediction_heads):
            logits_per_var.append(head(x))  # (batch, seq, vocab_per_var)

        # Stack: (batch, seq, N_VARIABLES, vocab_per_var)
        logits = tf.stack(logits_per_var, axis=2)

        # ── Regime Classification ─────────────────────────────────────
        # Use average across sequence for final regime probability
        # (batch, n_regimes)
        regime_probs = self.regime_head(tf.reduce_mean(x, axis=1))
        # Expand to (batch, seq, n_regimes)
        regime_probs_seq = all_regime_probs[-1]  # Use last block's regime attention

        # ── Continuous Forecast ───────────────────────────────────────
        forecast = self.forecast_head(x)  # (batch, seq, N_VARIABLES)

        return {
            'logits':       logits,
            'regime_probs': regime_probs_seq,
            'regime_class': regime_probs,
            'forecast':     forecast,
            'attn_weights': all_attn_weights,
            'hidden':       x
        }

    def predict_next(
        self,
        token_ids: tf.Tensor,
        temperature: float = 1.0,
        top_k: int = 10
    ) -> tf.Tensor:
        """
        Autoregressively predict the next economic state.

        Temperature controls uncertainty:
            temperature < 1: more confident, less diverse predictions
            temperature > 1: more uncertain, more diverse
            temperature = 0: argmax (deterministic forecast)

        Top-k sampling: only sample from the top-k most probable bins.
        This prevents wildly implausible economic outcomes.

        Economic interpretation:
            We're sampling from the model's learned distribution over
            possible next-period economic states. Multiple samples
            give us a distribution of scenarios — like the Fed's
            "fan chart" of GDP projections.

        Args:
            token_ids: (batch, seq_len, N_VARIABLES) — context
            temperature: float
            top_k: int — sample from top k bins only

        Returns:
            next_tokens: (batch, N_VARIABLES) — predicted next time step
        """
        outputs = self(token_ids, training=False)
        # Take logits at the LAST position
        last_logits = outputs['logits'][:, -1, :, :]  # (batch, N_VARIABLES, vocab)

        next_tokens = []
        for v in range(N_VARIABLES):
            var_logits = last_logits[:, v, :]  # (batch, vocab)

            if temperature == 0:
                # Deterministic: argmax
                next_tok = tf.argmax(var_logits, axis=-1, output_type=tf.int32)
            else:
                # Temperature scaling
                scaled = var_logits / temperature

                # Top-k filtering
                if top_k > 0:
                    top_k_values, _ = tf.math.top_k(scaled, k=top_k)
                    min_values = top_k_values[:, -1:]  # minimum of top-k
                    scaled = tf.where(scaled < min_values, tf.fill(tf.shape(scaled), -1e9), scaled)

                # Sample from distribution
                next_tok = tf.cast(
                    tf.squeeze(tf.random.categorical(scaled, num_samples=1), axis=-1),
                    tf.int32
                )

            next_tokens.append(next_tok)

        return tf.stack(next_tokens, axis=-1)  # (batch, N_VARIABLES)

    def generate_scenario(
        self,
        seed_tokens: tf.Tensor,
        n_steps: int = 12,
        temperature: float = 0.8,
        n_scenarios: int = 10
    ) -> tf.Tensor:
        """
        Generate multiple economic scenarios for the next n_steps months.

        This is EconFormer's flagship capability:
        Given current economic conditions, generate plausible future paths.

        Applications:
        - Fed stress testing (what if inflation stays high for 2 years?)
        - Portfolio risk management (generate recession scenarios)
        - Policy analysis (what happens if rates rise 200bps?)

        Args:
            seed_tokens:  (1, seq_len, N_VARIABLES) — current conditions
            n_steps:      forecast horizon in months
            n_scenarios:  number of Monte Carlo paths to generate
            temperature:  sampling temperature

        Returns:
            scenarios: (n_scenarios, n_steps, N_VARIABLES) — token IDs
        """
        # Replicate seed for parallel scenario generation
        # (1, seq, V) → (n_scenarios, seq, V)
        context = tf.tile(seed_tokens, [n_scenarios, 1, 1])

        generated = []
        for step in range(n_steps):
            next_tok = self.predict_next(context, temperature=temperature)
            # next_tok: (n_scenarios, V)
            generated.append(next_tok)

            # Append to context (sliding window)
            next_tok_expanded = next_tok[:, tf.newaxis, :]  # (n_scen, 1, V)
            context = tf.concat([context[:, 1:, :], next_tok_expanded], axis=1)

        # Stack: (n_steps, n_scenarios, V) → (n_scenarios, n_steps, V)
        scenarios = tf.stack(generated, axis=1)
        return scenarios

    def get_attention_maps(self, token_ids: tf.Tensor) -> List[tf.Tensor]:
        """
        Extract attention maps for interpretability.

        Use case: "What did the model attend to when predicting
        the 2024 inflation reading?"

        Returns list of attention maps, one per transformer layer.
        Each: (batch, n_heads, seq_len, seq_len)
        """
        outputs = self(token_ids, training=False)
        return outputs['attn_weights']

    def detect_regime(self, token_ids: tf.Tensor) -> tf.Tensor:
        """
        Detect the current economic regime.

        Returns regime probabilities: (batch, n_regimes)
        argmax → current regime ID.

        This is unsupervised regime detection — the model learned
        regime prototypes entirely from data structure, not labels.
        It may discover regimes that don't have standard names
        but are statistically coherent economic states.
        """
        outputs = self(token_ids, training=False)
        return outputs['regime_class']


def create_econformer(tokenizer, cfg: ModelConfig = MODEL_CFG) -> EconFormer:
    """
    Factory function: creates and initializes EconFormer.
    Runs a dummy forward pass to build all weights.
    """
    model = EconFormer(tokenizer, cfg)

    # Build model with dummy input
    dummy_input = tf.zeros(
        (1, cfg.seq_len, N_VARIABLES),
        dtype=tf.int32
    )
    _ = model(dummy_input, training=False)

    n_params = sum(
        np.prod(v.shape) for v in model.trainable_variables
    )
    print(f"✓ EconFormer built: {n_params:,} trainable parameters")
    print(f"  Layers:    {cfg.n_layers}")
    print(f"  d_model:   {cfg.d_model}")
    print(f"  n_heads:   {cfg.n_heads}")
    print(f"  Variables: {N_VARIABLES}")
    print(f"  Vocab:     {tokenizer.total_vocab_size}")

    return model

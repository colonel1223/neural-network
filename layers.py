"""
EconFormer Transformer Layers
==============================
The building blocks that compose into the full transformer.

Key additions beyond standard transformers:
1. Economic Cycle Positional Encoding — captures business cycle frequencies
2. Variable Embedding — each economic variable gets its own learned embedding
3. Regime-gated Feed-Forward — FFN weights modulated by economic regime
"""

import tensorflow as tf
import numpy as np
from typing import Optional, Tuple

from config import (
    BUSINESS_CYCLE_PERIODS, ModelConfig, MODEL_CFG, N_VARIABLES
)
from model.attention import CausalEconomicAttention, EconomicRegimeAttention


class EconomicPositionalEncoding(tf.keras.layers.Layer):
    """
    Positional encoding that captures economic time structure.

    Standard sinusoidal PE (Vaswani et al., 2017):
        PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
        PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

    Problem: These frequencies are arbitrary. They don't align with
    known economic cycle periods (Kitchin: 40mo, Juglar: 108mo, etc.)

    EconFormer's solution: Mix standard PE with business-cycle-specific
    frequency components. The model can thus distinguish:
        "We're 12 months into a cycle" vs "We're 36 months in"
    which is crucial for forecasting turning points.

    This is like giving the model a "economic calendar" as context.
    """

    def __init__(self, cfg: ModelConfig = MODEL_CFG, **kwargs):
        super().__init__(**kwargs)
        self.cfg = cfg
        self.d_model = cfg.d_model

        # Learned position embeddings (on top of fixed sinusoidal)
        # These allow the model to learn position-specific biases
        self.learned_pe = self.add_weight(
            name="learned_pe",
            shape=(cfg.seq_len, cfg.d_model),
            initializer="zeros",
            trainable=True
        )

    def _build_fixed_pe(self) -> np.ndarray:
        pe = np.zeros((self.cfg.seq_len, self.cfg.d_model), dtype=np.float32)
        positions = np.arange(self.cfg.seq_len)[:, np.newaxis]
        i = np.arange(0, self.cfg.d_model, 2)
        div_term = np.exp(i * (-np.log(10000.0) / self.cfg.d_model))
        pe[:, 0::2] = np.sin(positions * div_term)
        pe[:, 1::2] = np.cos(positions * div_term[:self.cfg.d_model//2])
        cycle_dim_start = self.cfg.d_model // 2
        dim_per_cycle = max(1, (self.cfg.d_model - cycle_dim_start) // (2 * len(BUSINESS_CYCLE_PERIODS) + 1))
        for k, period in enumerate(BUSINESS_CYCLE_PERIODS):
            omega = 2 * np.pi / period
            start = cycle_dim_start + k * 2 * dim_per_cycle
            end_sin = start + dim_per_cycle
            end_cos = end_sin + dim_per_cycle
            if end_cos < self.cfg.d_model:
                pe[:, start:end_sin] += 0.3 * np.sin(omega * positions)
                pe[:, end_sin:end_cos] += 0.3 * np.cos(omega * positions)
        return pe

    def build(self, input_shape):
        # Store as a non-trainable weight (not tf.constant) to avoid tf.function scope issues
        pe_np = self._build_fixed_pe()
        self.fixed_pe = self.add_weight(
            name="fixed_pe",
            shape=(self.cfg.seq_len, self.cfg.d_model),
            initializer=tf.keras.initializers.Constant(pe_np),
            trainable=False  # fixed, not learned
        )
        super().build(input_shape)

    def call(self, x: tf.Tensor) -> tf.Tensor:
        """
        Args:
            x: (batch, seq_len, d_model)
        Returns:
            x + positional_encoding: same shape
        """
        seq_len = tf.shape(x)[1]

        # Combine fixed sinusoidal + learned + business cycle components
        pe = self.fixed_pe[:seq_len] + self.learned_pe[:seq_len]

        return x + pe[tf.newaxis, :, :]  # broadcast over batch


class VariableEmbedding(tf.keras.layers.Layer):
    """
    Embeds economic variables into d_model dimensional space.

    We have two types of embeddings:
    1. Token embeddings: one per (variable, bin) combination
       → Maps discretized values to vectors
    2. Variable type embeddings: one per variable
       → Tells the model "this is the inflation token" vs "unemployment token"

    This is analogous to BERT's [token_embedding + position_embedding + type_embedding].
    Here we use [token_embedding + type_embedding] and add positional encoding separately.

    Economic motivation:
    A 5% value means very different things for:
        - Unemployment (normal → near NAIRU)
        - Inflation (high → above target)
        - Fed Funds Rate (moderate → accommodative in some eras)
    
    Variable type embeddings allow the model to contextualize values.
    """

    def __init__(self, tokenizer, cfg: ModelConfig = MODEL_CFG, **kwargs):
        super().__init__(**kwargs)
        self.cfg = cfg
        self.tokenizer = tokenizer

        # Token embeddings: total_vocab_size × d_model
        # One row per (variable, bin) combination
        self.token_embedding = tf.keras.layers.Embedding(
            input_dim=tokenizer.total_vocab_size,
            output_dim=cfg.d_model,
            name="token_embedding"
        )

        # Variable type embeddings: N_VARIABLES × d_model
        # One row per economic variable
        self.variable_embedding = tf.keras.layers.Embedding(
            input_dim=N_VARIABLES,
            output_dim=cfg.d_model,
            name="variable_embedding"
        )

        self.dropout = tf.keras.layers.Dropout(cfg.dropout_rate)
        self.layer_norm = tf.keras.layers.LayerNormalization(epsilon=1e-6)

    def call(
        self,
        token_ids: tf.Tensor,
        training: bool = False
    ) -> tf.Tensor:
        """
        Args:
            token_ids: (batch, seq_len, N_VARIABLES) — integer token IDs

        Returns:
            embeddings: (batch, seq_len, N_VARIABLES * d_model) or
                        (batch, seq_len, d_model) after aggregation
        """
        batch = tf.shape(token_ids)[0]
        seq_len = tf.shape(token_ids)[1]

        # Token embeddings: (batch, seq, V, d_model)
        tok_emb = self.token_embedding(token_ids)

        # Variable type embeddings: broadcast over batch and seq
        var_ids = tf.range(N_VARIABLES, dtype=tf.int32)  # (V,)
        var_emb = self.variable_embedding(var_ids)        # (V, d_model)
        var_emb = var_emb[tf.newaxis, tf.newaxis, :, :]  # (1, 1, V, d_model)

        # Combine: token value + variable identity
        combined = tok_emb + var_emb  # (batch, seq, V, d_model)

        # Aggregate across variables by averaging
        # This creates a single d_model vector per time step that
        # summarizes the entire economic state at that point in time
        output = tf.reduce_mean(combined, axis=2)  # (batch, seq, d_model)

        output = self.layer_norm(output)
        output = self.dropout(output, training=training)

        return output


class EconomicFeedForward(tf.keras.layers.Layer):
    """
    Position-wise Feed-Forward Network with Economic Gating.

    Standard FFN (Vaswani et al., 2017):
        FFN(x) = max(0, xW_1 + b_1) W_2 + b_2

    EconFormer addition — Regime-Gated FFN:
        gate = sigmoid(regime_signal @ W_gate)
        FFN(x) = (activation(xW_1 + b_1) * gate) @ W_2 + b_2

    The gate is derived from the current economic regime signal,
    allowing the FFN to apply different transformations based on
    which regime the economy is in.

    This is analogous to:
        - Highway Networks (Srivastava et al., 2015)
        - Gated Linear Units (Dauphin et al., 2017)
        - Mixture of Experts (Shazeer et al., 2017)

    Economic interpretation: The FFN learns separate "expert" pathways
    for different economic conditions. The regime gate routes information
    through the appropriate pathway.
    """

    def __init__(self, cfg: ModelConfig = MODEL_CFG, **kwargs):
        super().__init__(**kwargs)
        self.cfg = cfg

        # Standard FFN layers
        self.dense1 = tf.keras.layers.Dense(
            cfg.d_ff,
            activation=None,  # we apply activation manually
            name="ffn_1"
        )
        self.dense2 = tf.keras.layers.Dense(
            cfg.d_model,
            name="ffn_2"
        )

        # Gating mechanism
        self.gate_dense = tf.keras.layers.Dense(
            cfg.d_ff,
            activation="sigmoid",
            name="regime_gate"
        )

        self.dropout = tf.keras.layers.Dropout(cfg.dropout_rate)

    def call(
        self,
        x: tf.Tensor,
        training: bool = False
    ) -> tf.Tensor:
        """
        Args:
            x: (batch, seq_len, d_model)
        Returns:
            output: (batch, seq_len, d_model)
        """
        # Gated activation (SwiGLU-style, used in LLaMA, PaLM)
        # Standard: GELU(xW_1) @ W_2
        # Gated:    (GELU(xW_1) * sigmoid(xW_gate)) @ W_2
        hidden = self.dense1(x)          # (batch, seq, d_ff)
        gate   = self.gate_dense(x)      # (batch, seq, d_ff)

        # GELU activation (smoother than ReLU, better for language-like tasks)
        hidden = tf.keras.activations.gelu(hidden, approximate=True)

        # Element-wise gating
        hidden = hidden * gate           # (batch, seq, d_ff)
        hidden = self.dropout(hidden, training=training)

        output = self.dense2(hidden)     # (batch, seq, d_model)
        return output


class EconFormerBlock(tf.keras.layers.Layer):
    """
    Single transformer block in EconFormer.

    Architecture (Pre-LayerNorm, following GPT-2, T5):
        x = x + SelfAttention(LayerNorm(x))
        x = x + RegimeAttention(LayerNorm(x))
        x = x + FFN(LayerNorm(x))

    Why Pre-LN instead of Post-LN (original transformer)?
    Pre-LN (normalize before the sub-layer) is more stable at initialization
    and doesn't require learning rate warmup as aggressively.
    This matters for economic data where we have limited samples —
    a rocky training startup wastes precious data.

    The key additions over a standard transformer block:
    1. CausalEconomicAttention instead of standard MHA
       → Brings in economic prior knowledge
    2. EconomicRegimeAttention as second attention layer
       → Allows regime-conditional processing
    3. EconomicFeedForward with gating
       → Regime-dependent transformations
    """

    def __init__(self, cfg: ModelConfig = MODEL_CFG, **kwargs):
        super().__init__(**kwargs)
        self.cfg = cfg

        # ── Self-Attention (temporal) ─────────────────────────────────
        # Attends across TIME: "what past economic states matter now?"
        self.self_attention = CausalEconomicAttention(cfg, name="self_attn")
        self.ln1 = tf.keras.layers.LayerNormalization(epsilon=1e-6)

        # ── Regime Attention (cross) ───────────────────────────────────
        # Attends across REGIMES: "which economic regime are we in?"
        self.regime_attention = EconomicRegimeAttention(cfg, name="regime_attn")
        self.ln2 = tf.keras.layers.LayerNormalization(epsilon=1e-6)

        # ── Feed-Forward ───────────────────────────────────────────────
        self.ffn = EconomicFeedForward(cfg, name="ffn")
        self.ln3 = tf.keras.layers.LayerNormalization(epsilon=1e-6)

        # Residual dropout
        self.dropout = tf.keras.layers.Dropout(cfg.dropout_rate)

    def call(
        self,
        x: tf.Tensor,
        mask: Optional[tf.Tensor] = None,
        training: bool = False
    ) -> Tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
        """
        Args:
            x:        (batch, seq_len, d_model)
            mask:     causal mask (optional)
            training: bool

        Returns:
            x:             (batch, seq_len, d_model) — updated representation
            attn_weights:  (batch, heads, seq, seq) — for interpretability
            regime_probs:  (batch, seq, n_regimes) — for regime detection
        """
        # ── 1. Self-Attention with Economic Prior ─────────────────────
        # Pre-norm: normalize before attention
        attn_out, attn_weights = self.self_attention(
            self.ln1(x), mask=mask, training=training
        )
        x = x + self.dropout(attn_out, training=training)

        # ── 2. Regime Attention ───────────────────────────────────────
        regime_out, regime_probs = self.regime_attention(
            self.ln2(x), training=training
        )
        x = x + self.dropout(regime_out, training=training)

        # ── 3. Feed-Forward ───────────────────────────────────────────
        ffn_out = self.ffn(self.ln3(x), training=training)
        x = x + self.dropout(ffn_out, training=training)

        return x, attn_weights, regime_probs


def make_causal_mask(seq_len: int) -> tf.Tensor:
    """
    Create a causal attention mask — the lower triangular mask.

    The causal mask ensures position i can only attend to positions ≤ i.

    mask[i, j] = 0 if i ≥ j (can attend)
    mask[i, j] = 1 if i < j (cannot attend to future)

    After adding -1e9 to future positions and applying softmax,
    these become essentially 0 probability.

    Shape: (1, 1, seq_len, seq_len) — broadcast over batch and heads.

    Economic interpretation:
    In real-time forecasting, when we're at time t, we cannot know t+1.
    The Fed cannot know next month's CPI before the BLS releases it.
    This mask enforces that constraint at the architectural level.
    """
    # Upper triangular matrix of ones (excluding diagonal)
    mask = 1 - tf.linalg.band_part(tf.ones((seq_len, seq_len)), -1, 0)
    # Add batch and head dimensions for broadcasting
    return mask[tf.newaxis, tf.newaxis, :, :]  # (1, 1, seq, seq)

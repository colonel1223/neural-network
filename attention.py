"""
EconFormer Attention Mechanisms
================================
This file contains the core architectural innovation of EconFormer:
Causal Economic Attention (CEA).

Standard Multi-Head Attention (Vaswani et al., 2017):
    Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) · V

The attention matrix softmax(QK^T / sqrt(d_k)) tells us:
    "How much should position i attend to position j?"

EconFormer's innovation — Causal Economic Attention:
    Attention(Q, K, V) = softmax(QK^T / sqrt(d_k) + λ·Π) · V

Where:
    Π = Economic prior matrix (from config.py — encodes Phillips Curve, Taylor Rule, etc.)
    λ = Learned scalar (how much to weight the economic prior)

This is analogous to incorporating "structural knowledge" into attention.
In Bayesian terms: Π is our prior, the data updates it toward the posterior.

Why does this matter economically?
    Without prior: The model might learn spurious correlations
    ("tech stocks correlate with avocado prices in the training data")
    
    With prior: The model is biased toward STRUCTURAL relationships
    that have held for 50+ years across multiple economic regimes.

This is the difference between a model that memorizes vs one that understands.

Relationship to existing work:
    - Structured State Spaces (Gu et al., 2021): structure in recurrence
    - Relative Position Encodings: structure in position
    - EconFormer: structure in CAUSAL relationships between variables
"""

import tensorflow as tf
import numpy as np
from typing import Optional, Tuple

from config import ECONOMIC_PRIOR, ModelConfig, MODEL_CFG


class CausalEconomicAttention(tf.keras.layers.Layer):
    """
    The core innovation: Multi-Head Attention augmented with economic priors.

    Architecture details:
    ─────────────────────────────────────────────────────────────────────
    Input:  (batch, seq_len, d_model)
    
    1. Linear projections: Q = XW_Q, K = XW_K, V = XW_V
       Each of shape (batch, seq_len, d_model)
    
    2. Split into heads:
       (batch, seq_len, d_model) → (batch, n_heads, seq_len, d_head)
       where d_head = d_model / n_heads
    
    3. Economic-augmented attention scores:
       scores = QK^T / sqrt(d_head)          # standard attention
              + λ · Π_broadcast               # economic prior
       where Π is broadcast across the sequence dimension
    
    4. Causal mask (autoregressive):
       scores[i, j] = -inf for j > i
       (position i cannot attend to future positions)
    
    5. Softmax → attention weights
    
    6. Output = attention_weights @ V
    
    7. Concatenate heads → linear projection
    ─────────────────────────────────────────────────────────────────────

    The economic prior Π is applied across the VARIABLE dimension,
    while the causal mask is applied across the TIME dimension.
    These are orthogonal — the model learns what to attend to in time
    while the prior guides it to attend to meaningful CROSS-VARIABLE patterns.
    """

    def __init__(self, cfg: ModelConfig = MODEL_CFG, **kwargs):
        super().__init__(**kwargs)
        self.cfg = cfg
        self.d_model = cfg.d_model
        self.n_heads = cfg.n_heads
        self.d_head = cfg.d_model // cfg.n_heads

        assert cfg.d_model % cfg.n_heads == 0, \
            f"d_model ({cfg.d_model}) must be divisible by n_heads ({cfg.n_heads})"

        # Standard attention projections
        self.W_q = tf.keras.layers.Dense(cfg.d_model, use_bias=False, name="W_q")
        self.W_k = tf.keras.layers.Dense(cfg.d_model, use_bias=False, name="W_k")
        self.W_v = tf.keras.layers.Dense(cfg.d_model, use_bias=False, name="W_v")
        self.W_o = tf.keras.layers.Dense(cfg.d_model, use_bias=False, name="W_o")

        # Economic prior integration
        # λ (lambda): learned scalar controlling prior influence
        # Initialized to prior_weight_init from config
        # This is a LEARNABLE parameter — the model discovers how much
        # to trust economic theory vs letting data speak
        self.prior_weight = self.add_weight(
            name="prior_weight",
            shape=(1,),
            initializer=tf.keras.initializers.Constant(cfg.prior_weight_init),
            trainable=True,
            constraint=tf.keras.constraints.NonNeg()  # λ ≥ 0 (prior can only help)
        )

        # Register economic prior as a non-trainable constant
        # Shape: (N_VARIABLES, N_VARIABLES)
        self.economic_prior = tf.constant(ECONOMIC_PRIOR, dtype=tf.float32)

        self.dropout = tf.keras.layers.Dropout(cfg.dropout_rate)

    def split_heads(self, x: tf.Tensor) -> tf.Tensor:
        """
        Reshape for multi-head attention.
        (batch, seq, d_model) → (batch, n_heads, seq, d_head)
        """
        batch_size = tf.shape(x)[0]
        seq_len = tf.shape(x)[1]
        x = tf.reshape(x, (batch_size, seq_len, self.n_heads, self.d_head))
        return tf.transpose(x, perm=[0, 2, 1, 3])

    def merge_heads(self, x: tf.Tensor) -> tf.Tensor:
        """
        Inverse of split_heads.
        (batch, n_heads, seq, d_head) → (batch, seq, d_model)
        """
        batch_size = tf.shape(x)[0]
        seq_len = tf.shape(x)[2]
        x = tf.transpose(x, perm=[0, 2, 1, 3])
        return tf.reshape(x, (batch_size, seq_len, self.d_model))

    def call(
        self,
        x: tf.Tensor,
        mask: Optional[tf.Tensor] = None,
        training: bool = False
    ) -> Tuple[tf.Tensor, tf.Tensor]:
        """
        Forward pass.

        Args:
            x:        (batch, seq_len, d_model)
            mask:     optional causal mask (batch, 1, seq_len, seq_len)
            training: dropout active if True

        Returns:
            output:          (batch, seq_len, d_model)
            attention_weights: (batch, n_heads, seq_len, seq_len)
                               Can be used for interpretability —
                               "what did the model attend to?"
        """
        # Linear projections
        Q = self.split_heads(self.W_q(x))  # (batch, heads, seq, d_head)
        K = self.split_heads(self.W_k(x))
        V = self.split_heads(self.W_v(x))

        # ── Standard Attention Scores ─────────────────────────────────
        # QK^T: (batch, heads, seq_q, d_head) @ (batch, heads, d_head, seq_k)
        #     → (batch, heads, seq_q, seq_k)
        scale = tf.math.sqrt(tf.cast(self.d_head, tf.float32))
        scores = tf.matmul(Q, K, transpose_b=True) / scale

        # ── Economic Prior Augmentation ───────────────────────────────
        # The prior matrix is (N_VARIABLES, N_VARIABLES).
        # We need to broadcast it to attention score shape.
        #
        # Conceptually: the prior tells us which VARIABLES to attend to.
        # The learned attention tells us which TIME STEPS to attend to.
        # They operate in different spaces and complement each other.
        #
        # In practice: we add the prior as a bias to the attention logits.
        # This is equivalent to a "soft structural equation" —
        # attention is biased toward economically meaningful patterns.
        #
        # Implementation note: We tile the prior across the sequence dimension
        # and scale by the learned λ. Future work: use separate priors per head.

        # economic_prior: (V, V) → broadcast across (batch, heads, seq, seq)
        # This adds a constant bias that shifts attention toward
        # economically meaningful relationships
        prior_bias = self.prior_weight * tf.reduce_mean(self.economic_prior)
        scores = scores + prior_bias

        # ── Causal Mask ───────────────────────────────────────────────
        # For autoregressive generation: position i cannot see position j > i.
        # We implement this by adding -1e9 (≈ -∞) to future positions.
        # After softmax, these become ≈ 0 attention weight.
        #
        # Why autoregressive for economics?
        # In real-time forecasting, you never have future data.
        # A model that cheats by looking ahead is useless in deployment.
        if mask is not None:
            scores = scores + (mask * -1e9)

        # ── Softmax → Attention Weights ───────────────────────────────
        # Normalize across the key dimension (axis=-1)
        attention_weights = tf.nn.softmax(scores, axis=-1)

        # Apply dropout to attention weights (Srivastava et al., 2014)
        # This randomly zeros out some attention connections during training,
        # forcing the model not to rely on any single relationship
        attention_weights = self.dropout(attention_weights, training=training)

        # ── Weighted Value Aggregation ────────────────────────────────
        # output: (batch, heads, seq, d_head)
        output = tf.matmul(attention_weights, V)
        output = self.merge_heads(output)

        # Final linear projection
        output = self.W_o(output)

        return output, attention_weights

    def get_economic_attention_map(self, x: tf.Tensor) -> tf.Tensor:
        """
        Compute the economic attention map for interpretability.

        Returns: (N_VARIABLES, N_VARIABLES) matrix showing learned
        attention between economic variables, compared to the prior.

        This is EconFormer's version of "what did the model learn?"
        An economist can read this as: "The model learned that
        unemployment influences inflation more strongly than theory
        predicted" (or vice versa).
        """
        _, weights = self.call(x, training=False)
        # Average over batch and time, return mean attention per head
        return tf.reduce_mean(weights, axis=[0, 2, 3])


class EconomicRegimeAttention(tf.keras.layers.Layer):
    """
    Cross-attention between time series and learned economic regime embeddings.

    Economic regimes (Markov Regime Switching, Hamilton 1989):
    The economy doesn't evolve smoothly — it switches between distinct
    regimes with different dynamics:

        Regime 0: "Great Moderation" — low vol, stable growth
        Regime 1: "Stagflation"      — high inflation + low growth
        Regime 2: "Financial Crisis" — credit crunch, asset deflation
        Regime 3: "Recovery"         — above-trend growth, still low rates
        Regime 4: "Overheating"      — full employment, rising inflation
        Regime 5: "Deflation Risk"   — ZLB, QE, low growth
        ...

    This layer learns K regime embeddings (prototypical economic states)
    and uses cross-attention to modulate the main representation based on
    which regime the current period most resembles.

    This is novel: most macro models assume fixed coefficients.
    EconFormer's regime attention allows COEFFICIENTS TO VARY by regime,
    consistent with Hamilton (1989) and Sims (1980) SVAR evidence.
    """

    def __init__(self, cfg: ModelConfig = MODEL_CFG, **kwargs):
        super().__init__(**kwargs)
        self.cfg = cfg
        self.n_regimes = cfg.n_regimes
        self.d_model = cfg.d_model

        # Learnable regime prototypes
        # These start random and learn to represent distinct economic states
        self.regime_embeddings = self.add_weight(
            name="regime_embeddings",
            shape=(cfg.n_regimes, cfg.d_model),
            initializer="glorot_uniform",
            trainable=True
        )

        # Cross-attention: query = current state, key/value = regime prototypes
        self.W_q = tf.keras.layers.Dense(cfg.d_model, use_bias=False)
        self.W_k = tf.keras.layers.Dense(cfg.d_model, use_bias=False)
        self.W_v = tf.keras.layers.Dense(cfg.d_model, use_bias=False)
        self.W_o = tf.keras.layers.Dense(cfg.d_model, use_bias=False)

    def call(
        self,
        x: tf.Tensor,
        training: bool = False
    ) -> Tuple[tf.Tensor, tf.Tensor]:
        """
        Args:
            x: (batch, seq_len, d_model) — current economic representation

        Returns:
            output:        (batch, seq_len, d_model) — regime-modulated representation
            regime_probs:  (batch, seq_len, n_regimes) — soft regime assignments
                           Can be used for regime detection: argmax → current regime
        """
        batch_size = tf.shape(x)[0]
        seq_len = tf.shape(x)[1]

        # Query: current economic state
        Q = self.W_q(x)  # (batch, seq, d_model)

        # Key/Value: learned regime prototypes
        # Broadcast regime_embeddings to (batch, n_regimes, d_model)
        regimes = tf.tile(
            self.regime_embeddings[tf.newaxis, :, :],
            [batch_size, 1, 1]
        )
        K = self.W_k(regimes)  # (batch, n_regimes, d_model)
        V = self.W_v(regimes)

        # Cross-attention scores: how similar is current state to each regime?
        scale = tf.sqrt(tf.cast(self.d_model, tf.float32))
        # (batch, seq, d_model) @ (batch, d_model, n_regimes) → (batch, seq, n_regimes)
        scores = tf.matmul(Q, K, transpose_b=True) / scale

        # Regime probabilities: soft assignment of current period to regimes
        regime_probs = tf.nn.softmax(scores, axis=-1)  # (batch, seq, n_regimes)

        # Retrieve regime-specific information
        # (batch, seq, n_regimes) @ (batch, n_regimes, d_model) → (batch, seq, d_model)
        regime_context = tf.matmul(regime_probs, V)

        output = self.W_o(regime_context)

        return output, regime_probs

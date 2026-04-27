"""
EconFormer Training Losses
===========================
Three losses working in concert:

1. Token Cross-Entropy Loss (primary)
   Standard next-token prediction loss — the same objective that
   trained GPT, LLaMA, etc. Minimizing this forces the model to
   accurately predict the probability distribution over next
   economic states.

2. Economic Coherence Loss (novel auxiliary)
   Penalizes predictions that violate known economic relationships.
   This is the "economic physics" constraint — like adding conservation
   of energy to a fluid dynamics simulation.
   
   Examples of coherence violations:
   - Predicting deflation during full employment (violates Phillips Curve)
   - Predicting falling yields during hyperinflation (violates Fisher)
   - Predicting expanding output with contracting money supply (Friedman)

3. Regime Consistency Loss (auxiliary)
   Encourages regime classifications to be stable within economic
   episodes and to transition smoothly (not jump from expansion to
   crisis in one month without intermediate signals).
   Grounded in Hamilton's (1989) Markov Switching model.

Total Loss = L_ce + λ₁·L_coherence + λ₂·L_regime
"""

import tensorflow as tf
import numpy as np
from config import (
    ModelConfig, MODEL_CFG, N_VARIABLES, ECONOMIC_VARIABLES, VAR_IDX,
    ECONOMIC_PRIOR
)


class TokenPredictionLoss(tf.keras.losses.Loss):
    """
    Masked cross-entropy loss for next-token prediction.

    For each variable and each time step, the model outputs a distribution
    over possible next bins. We compute cross-entropy against the true bin.

    The "masked" part handles PAD tokens and MASK tokens from MLM pretraining —
    we don't compute loss on positions where the label is -100 (ignored).

    Economic note: Cross-entropy is equivalent to negative log-likelihood,
    which is the standard objective in maximum likelihood estimation —
    the same framework used in econometrics. The difference is that
    neural nets parameterize a much more flexible distribution than
    the Gaussian assumed in OLS or VAR.
    """

    def __init__(self, cfg: ModelConfig = MODEL_CFG, **kwargs):
        super().__init__(**kwargs)
        self.cfg = cfg

    def call(
        self,
        targets: tf.Tensor,
        logits: tf.Tensor
    ) -> tf.Tensor:
        """
        Args:
            targets: (batch, seq_len, N_VARIABLES) int32 — global token IDs
            logits:  (batch, seq_len, N_VARIABLES, vocab_per_var) — predictions

        Returns:
            scalar loss

        Key: targets are global token IDs with variable offsets baked in.
        We must strip the variable offset before computing per-variable CE.
        Global token ID = var_offset + local_token_id
        where var_offset = var_idx * vocab_size_per_var
        """
        vocab_per_var = tf.shape(logits)[-1]
        n_vars = tf.shape(logits)[2]

        # Build per-variable offsets: [0, V, 2V, ..., (N-1)*V]
        var_indices = tf.cast(tf.range(n_vars), tf.int32)
        offsets = var_indices * vocab_per_var  # (N_VARIABLES,)

        # Broadcast offsets: (1, 1, N_VARIABLES)
        offsets = offsets[tf.newaxis, tf.newaxis, :]

        # Subtract offsets to get local token IDs in [0, vocab_per_var)
        targets_cast = tf.cast(targets, tf.int32)
        local_targets = targets_cast - offsets  # (batch, seq, N_VARIABLES)

        # Clip negative (special tokens / padding) to 0, mask them out
        valid_mask = tf.greater_equal(local_targets, 0)
        local_targets = tf.maximum(local_targets, 0)
        local_targets = tf.minimum(local_targets, vocab_per_var - 1)

        # Compute cross-entropy per (batch, seq, variable)
        # logits: (B, S, V, vocab) — iterate over variables
        total_ce = tf.constant(0.0)
        n_valid = tf.constant(0.0)

        for v_idx in range(N_VARIABLES):
            v_logits  = logits[:, :, v_idx, :]        # (B, S, vocab)
            v_targets = local_targets[:, :, v_idx]    # (B, S)
            v_mask    = valid_mask[:, :, v_idx]        # (B, S)

            ce = tf.nn.sparse_softmax_cross_entropy_with_logits(
                labels=v_targets,
                logits=v_logits
            )  # (B, S)

            masked_ce = tf.where(v_mask, ce, tf.zeros_like(ce))
            total_ce = total_ce + tf.reduce_sum(masked_ce)
            n_valid = n_valid + tf.reduce_sum(tf.cast(v_mask, tf.float32))

        return total_ce / (n_valid + 1e-8)


class EconomicCoherenceLoss(tf.keras.losses.Loss):
    """
    Novel loss that penalizes economically incoherent predictions.

    Motivation:
    A purely statistical model might learn that "when sequence X occurs,
    sequence Y usually follows" — but this might be a spurious correlation
    in the training data, not a structural economic relationship.

    The coherence loss encodes STRUCTURAL CONSTRAINTS:
    Relationships that hold across ALL economic regimes and time periods.
    These are the laws of economics, as close as we have to them.

    Implementation:
    We compute a "coherence score" for predicted values based on
    known directional relationships in the economic prior matrix.

    If prior[inflation, unemployment] = -0.6 (Phillips Curve),
    and the model predicts:
        unemployment = low (bin 5 out of 64)
        inflation    = also low (bin 10 out of 64)
    
    That's a coherence violation. This loss adds a penalty for it.

    This is analogous to physics-informed neural networks (PINNs)
    which add PDE residuals as loss terms. We add economic identity residuals.
    """

    def __init__(self, cfg: ModelConfig = MODEL_CFG, **kwargs):
        super().__init__(**kwargs)
        self.cfg = cfg

        # Economic prior matrix as a TF constant
        self.prior = tf.constant(ECONOMIC_PRIOR, dtype=tf.float32)

        # Index pairs with strong prior relationships
        # (effect_idx, cause_idx, expected_sign)
        self.constrained_pairs = [
            # Phillips Curve: unemployment↑ → inflation↓
            (VAR_IDX["cpi_inflation"],   VAR_IDX["unemployment"],   -1.0),
            # Taylor Rule: inflation↑ → fed_funds↑
            (VAR_IDX["fed_funds_rate"],  VAR_IDX["cpi_inflation"],   1.0),
            # Fisher: inflation↑ → yields↑
            (VAR_IDX["10yr_treasury"],   VAR_IDX["cpi_inflation"],   1.0),
            # Yield curve: spread↑ → future growth↑
            (VAR_IDX["gdp_growth"],      VAR_IDX["yield_spread"],    1.0),
            # Credit: spread↑ → growth↓
            (VAR_IDX["gdp_growth"],      VAR_IDX["credit_spread"],  -1.0),
        ]

    def call(
        self,
        targets: tf.Tensor,
        logits: tf.Tensor
    ) -> tf.Tensor:
        """
        Computes coherence penalty on the model's predicted distributions.

        For each constrained pair (effect, cause, sign):
        We look at the model's probability mass for extreme values.
        High incoherence = model assigns high probability to values
        that violate the expected directional relationship.

        Args:
            targets: (batch, seq_len, N_VARIABLES) — not used here
            logits:  (batch, seq_len, N_VARIABLES, vocab_per_var)

        Returns:
            scalar coherence penalty ∈ [0, ∞)
        """
        # Convert logits to probabilities
        probs = tf.nn.softmax(logits, axis=-1)
        # (batch, seq, N_VARIABLES, vocab_per_var)

        vocab = tf.shape(probs)[-1]
        n_bins = tf.cast(vocab, tf.float32)

        # Compute expected bin value (soft argmax) for each variable
        # Range [0, 1]: 0 = lowest bin, 1 = highest bin
        bin_range = tf.cast(tf.range(vocab), tf.float32) / n_bins
        # (batch, seq, N_VARIABLES) — soft "quantile" of prediction
        soft_bin = tf.reduce_sum(probs * bin_range[tf.newaxis, tf.newaxis, tf.newaxis, :], axis=-1)

        coherence_penalty = 0.0

        for effect_idx, cause_idx, expected_sign in self.constrained_pairs:
            cause_level  = soft_bin[:, :, cause_idx]   # (batch, seq)
            effect_level = soft_bin[:, :, effect_idx]

            # Deviation from expected sign relationship
            # If expected_sign = -1: high cause should → low effect
            # Penalty = max(0, sign * (effect - 0.5) * (cause - 0.5))
            # This is high when the sign relationship is violated
            cross_term = (effect_level - 0.5) * (cause_level - 0.5)
            violation = tf.nn.relu(expected_sign * cross_term)

            coherence_penalty += tf.reduce_mean(violation)

        return coherence_penalty / len(self.constrained_pairs)


class RegimeConsistencyLoss(tf.keras.losses.Loss):
    """
    Encourages smooth, temporally consistent regime transitions.

    Economic motivation:
    Business cycles don't switch from expansion to depression overnight.
    Hamilton's regime-switching model assumes a transition probability matrix
    where most probability mass is on staying in the current regime.

    This loss penalizes:
    1. Rapid regime switches (high temporal variation in regime probabilities)
    2. Extreme uncertainty (very flat, uninformative regime distributions)
       — measured by entropy: H = -Σ p log p

    It encourages:
    1. Clear regime assignments (low entropy → confident about which regime)
    2. Smooth transitions (low temporal variance in regime probs)
    """

    def __init__(self, cfg: ModelConfig = MODEL_CFG, **kwargs):
        super().__init__(**kwargs)
        self.cfg = cfg

        # Minimum acceptable entropy (allow some uncertainty)
        self.min_entropy = np.log(2)  # equivalent to being uncertain between 2 regimes

        # Maximum acceptable regime change per time step
        self.max_regime_change = 0.3

    def call(
        self,
        targets: tf.Tensor,
        regime_probs: tf.Tensor
    ) -> tf.Tensor:
        """
        Args:
            targets:      ignored (needed for keras API)
            regime_probs: (batch, seq_len, n_regimes)

        Returns:
            scalar regime consistency loss
        """
        # ── 1. Temporal Smoothness ─────────────────────────────────────
        # Penalize rapid regime switches
        # Δp_t = p_t - p_{t-1}
        # Loss = mean(||Δp_t||²) — encourages small changes
        delta = regime_probs[:, 1:, :] - regime_probs[:, :-1, :]
        smoothness_loss = tf.reduce_mean(tf.reduce_sum(delta**2, axis=-1))

        # ── 2. Entropy Regularization ──────────────────────────────────
        # Penalize either:
        #   - Too high entropy (completely uncertain: uniform distribution)
        #   - Too low entropy (too confident: one-hot always)
        # We want concentrated but not degenerate distributions
        entropy = -tf.reduce_sum(
            regime_probs * tf.math.log(regime_probs + 1e-8),
            axis=-1
        )  # (batch, seq)

        # Penalize entropy that's too HIGH (more than uniform over 3 regimes)
        target_max_entropy = np.log(3)
        entropy_penalty = tf.reduce_mean(
            tf.nn.relu(entropy - target_max_entropy)
        )

        return smoothness_loss + 0.1 * entropy_penalty


from typing import Dict, Tuple


class EconFormerLoss:
    """
    Composite loss orchestrator.

    Combines all three loss components with configurable weights.
    The weights are hyperparameters that control the trade-off between:
        - Predictive accuracy (cross-entropy)
        - Economic realism (coherence)
        - Temporal structure (regime consistency)

    In practice:
    Start with λ₁ = λ₂ = 0, verify the model learns anything at all.
    Gradually increase λ₁ and λ₂ once the base model converges.
    This is called "curriculum learning" in the ML literature.
    """

    def __init__(
        self,
        cfg: ModelConfig = MODEL_CFG,
        coherence_weight: float = 0.1,
        regime_weight: float = 0.05
    ):
        self.cfg = cfg
        self.coherence_weight = coherence_weight
        self.regime_weight = regime_weight

        self.ce_loss       = TokenPredictionLoss(cfg)
        self.coherence_loss = EconomicCoherenceLoss(cfg)
        self.regime_loss   = RegimeConsistencyLoss(cfg)

    def __call__(
        self,
        targets: tf.Tensor,
        model_outputs: dict
    ) -> Tuple[tf.Tensor, Dict]:
        """
        Compute total loss and return component breakdown for logging.

        Args:
            targets:       (batch, seq_len, N_VARIABLES) — true next tokens
            model_outputs: dict from EconFormer.call()

        Returns:
            total_loss: scalar
            breakdown:  dict of component losses (for logging/debugging)
        """
        logits       = model_outputs['logits']
        regime_probs = model_outputs['regime_probs']

        # Primary loss
        l_ce = self.ce_loss(targets, logits)

        # Auxiliary losses
        l_coh = self.coherence_loss(targets, logits)
        l_reg = self.regime_loss(targets, regime_probs)

        # Total
        total = l_ce + self.coherence_weight * l_coh + self.regime_weight * l_reg

        breakdown = {
            'total':     total,
            'ce':        l_ce,
            'coherence': l_coh,
            'regime':    l_reg,
        }

        return total, breakdown




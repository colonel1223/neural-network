"""
EconFormer Tokenizer
====================
One of the deepest conceptual moves in EconFormer:
treating continuous economic variables as a LANGUAGE.

Standard NLP: words → integers → embeddings
EconFormer:   float values → quantile bins → embeddings

Why? Because:
1. Transformers were built for discrete tokens. Giving them raw floats
   forces the embedding layer to do extrapolation, which it's bad at.
2. Quantile binning is distribution-free — it works regardless of
   whether inflation is 2% or 15% (Volcker era).
3. Each bin gets its own learned embedding, capturing non-linear
   relationships that linear scaling would miss.

This is the same insight behind Temporal Fusion Transformer (Lim et al., 2021)
but generalized to a full multi-variate economic language model.

Economic insight: Economic data is ORDINAL, not cardinal.
Going from 2% to 4% inflation matters differently than 8% to 10%,
but both are "2 percentage points." Quantile binning captures
the ordinal structure automatically.
"""

import numpy as np
import tensorflow as tf
from typing import Dict, List, Optional, Tuple
import pickle
import os

from config import ECONOMIC_VARIABLES, N_VARIABLES, VAR_IDX, ModelConfig, MODEL_CFG


class EconomicTokenizer:
    """
    Converts raw economic time series into discrete token sequences.

    Architecture:
        Raw floats → Per-variable quantile bins → Token IDs
        Token IDs → Embedding lookup → d_model vectors

    Each variable has its OWN bin boundaries, learned from training data
    via quantile fitting. This is crucial: unemployment's 5% means
    something very different from inflation's 5%.

    Special tokens (following NLP conventions, adapted for economics):
        [PAD] = 0    — padding for variable-length sequences
        [MASK] = 1   — masked token for self-supervised pretraining
        [CRISIS] = 2 — manually annotated crisis periods (2008, 2020)
        [REGIME] = 3 — regime change marker (e.g., Volcker disinflation)
    """

    PAD_TOKEN   = 0
    MASK_TOKEN  = 1
    CRISIS_TOKEN = 2
    REGIME_TOKEN = 3
    SPECIAL_TOKENS = 4  # offset for actual value bins

    def __init__(self, cfg: ModelConfig = MODEL_CFG):
        self.cfg = cfg
        self.n_bins = cfg.n_bins

        # Vocabulary size per variable:
        # n_bins value tokens + SPECIAL_TOKENS overhead
        self.vocab_size_per_var = self.n_bins + self.SPECIAL_TOKENS

        # Total vocabulary: each variable has its own token space
        # Variable v's tokens occupy [v * vocab_size_per_var : (v+1) * vocab_size_per_var]
        # This prevents the model from confusing "bin 5 of unemployment" with "bin 5 of inflation"
        self.total_vocab_size = N_VARIABLES * self.vocab_size_per_var

        # Quantile boundaries (fit from training data)
        # Shape: {variable_name: array of n_bins+1 boundaries}
        self.bin_boundaries: Dict[str, np.ndarray] = {}

        self.is_fit = False

    def fit(self, data: np.ndarray) -> "EconomicTokenizer":
        """
        Learn quantile boundaries from training data.

        Args:
            data: shape (n_timesteps, N_VARIABLES)
                  Each column is a time series for one economic variable.

        The quantiles are computed ONLY on training data.
        Never fit on validation or test data — that would be data leakage.
        """
        assert data.shape[1] == N_VARIABLES, \
            f"Expected {N_VARIABLES} variables, got {data.shape[1]}"

        for i, var_name in enumerate(ECONOMIC_VARIABLES):
            series = data[:, i]

            # Remove NaN values for fitting (real economic data has gaps)
            valid = series[~np.isnan(series)]

            # Compute quantile boundaries
            # linspace(0, 100, n_bins+1) gives n_bins+1 percentile points
            # creating n_bins intervals
            percentiles = np.linspace(0, 100, self.n_bins + 1)
            boundaries = np.percentile(valid, percentiles)

            # Ensure strictly increasing (handles ties in the data)
            boundaries = np.unique(boundaries)
            if len(boundaries) < self.n_bins + 1:
                # Pad with small epsilon if ties compressed our boundaries
                boundaries = np.linspace(boundaries[0], boundaries[-1], self.n_bins + 1)

            self.bin_boundaries[var_name] = boundaries.astype(np.float32)

        self.is_fit = True
        return self

    def encode(self, data: np.ndarray) -> np.ndarray:
        """
        Convert continuous economic data to token IDs.

        Args:
            data: shape (n_timesteps, N_VARIABLES) or (batch, n_timesteps, N_VARIABLES)

        Returns:
            token_ids: same leading shape, with values in [0, total_vocab_size)

        The encoding works as follows:
            1. Find which quantile bin the value falls into → bin_id (0 to n_bins-1)
            2. Add SPECIAL_TOKENS offset → value_token_id
            3. Add variable offset → global_token_id

        This global_token_id uniquely identifies:
            "variable v at quantile bin b"
        which is exactly what we want the model to learn embeddings for.
        """
        assert self.is_fit, "Call .fit() before .encode()"

        squeeze = data.ndim == 2
        if squeeze:
            data = data[np.newaxis]  # (1, T, V)

        batch, T, V = data.shape
        token_ids = np.zeros((batch, T, V), dtype=np.int32)

        for i, var_name in enumerate(ECONOMIC_VARIABLES):
            boundaries = self.bin_boundaries[var_name]
            values = data[:, :, i]  # (batch, T)

            # np.digitize: returns which bin each value falls into
            # Clip to [0, n_bins-1] to handle out-of-range values gracefully
            bins = np.digitize(values, boundaries[1:-1])  # exclude first/last
            bins = np.clip(bins, 0, self.n_bins - 1)

            # Handle NaN → PAD token
            nan_mask = np.isnan(values)
            bins[nan_mask] = self.PAD_TOKEN

            # Add special token offset + variable offset
            var_offset = i * self.vocab_size_per_var
            token_ids[:, :, i] = np.where(
                nan_mask,
                self.PAD_TOKEN,
                bins + self.SPECIAL_TOKENS + var_offset
            )

        if squeeze:
            token_ids = token_ids[0]

        return token_ids

    def decode(self, token_ids: np.ndarray) -> np.ndarray:
        """
        Convert token IDs back to continuous values (approximate).

        Returns the bin midpoint for each token.
        Used for generating economic forecasts in interpretable units.
        """
        assert self.is_fit, "Call .fit() before .decode()"

        squeeze = token_ids.ndim == 2
        if squeeze:
            token_ids = token_ids[np.newaxis]

        batch, T, V = token_ids.shape
        values = np.zeros((batch, T, V), dtype=np.float32)

        for i, var_name in enumerate(ECONOMIC_VARIABLES):
            boundaries = self.bin_boundaries[var_name]
            var_offset = i * self.vocab_size_per_var
            tids = token_ids[:, :, i]

            # Recover bin index
            bin_ids = tids - self.SPECIAL_TOKENS - var_offset
            bin_ids = np.clip(bin_ids, 0, self.n_bins - 1)

            # Return bin midpoint
            midpoints = (boundaries[:-1] + boundaries[1:]) / 2
            values[:, :, i] = midpoints[bin_ids]

            # Special tokens → NaN
            special_mask = tids < self.SPECIAL_TOKENS
            values[:, :, i][special_mask] = np.nan

        if squeeze:
            values = values[0]

        return values

    def mask_tokens(
        self,
        token_ids: np.ndarray,
        mask_prob: float = 0.15
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        BERT-style masked language modeling for economic data.

        Economic insight: This is like asking the model to "fill in the blank"
        when some economic indicators are missing. In practice:
        - Central banks often have INCOMPLETE data when making decisions
        - This pretraining objective forces the model to learn relationships
          between variables, not just temporal patterns

        MLM masking strategy (following original BERT):
            80% → replace with [MASK] token
            10% → replace with random token (robustness)
            10% → keep original (calibration)

        Returns:
            masked_ids: input with some tokens replaced
            labels:     original token_ids (target for loss)
            mask:       boolean array, True where masking occurred
        """
        masked_ids = token_ids.copy()
        labels = token_ids.copy()
        mask = np.zeros_like(token_ids, dtype=bool)

        # Don't mask special tokens
        maskable = token_ids >= self.SPECIAL_TOKENS

        rand = np.random.random(token_ids.shape)
        mask_positions = maskable & (rand < mask_prob)
        mask = mask_positions

        rand2 = np.random.random(token_ids.shape)

        # 80% → MASK token
        replace_with_mask = mask_positions & (rand2 < 0.8)
        masked_ids[replace_with_mask] = self.MASK_TOKEN

        # 10% → random token
        replace_with_rand = mask_positions & (rand2 >= 0.8) & (rand2 < 0.9)
        random_tokens = np.random.randint(
            self.SPECIAL_TOKENS,
            self.total_vocab_size,
            size=token_ids.shape
        )
        masked_ids[replace_with_rand] = random_tokens[replace_with_rand]

        # 10% → unchanged (mask_positions & rand2 >= 0.9)
        # masked_ids unchanged for these positions

        # Labels: -100 at non-masked positions (ignore in loss, following HuggingFace convention)
        labels[~mask_positions] = -100

        return masked_ids, labels, mask

    def save(self, path: str):
        with open(path, 'wb') as f:
            pickle.dump({
                'bin_boundaries': self.bin_boundaries,
                'n_bins': self.n_bins,
                'is_fit': self.is_fit
            }, f)

    @classmethod
    def load(cls, path: str, cfg: ModelConfig = MODEL_CFG) -> "EconomicTokenizer":
        tok = cls(cfg)
        with open(path, 'rb') as f:
            state = pickle.load(f)
        tok.bin_boundaries = state['bin_boundaries']
        tok.n_bins = state['n_bins']
        tok.is_fit = state['is_fit']
        return tok


class EconomicTextTokenizer:
    """
    Simple tokenizer for economic text (Fed statements, FOMC minutes, news).

    EconFormer is multimodal:
        Numerical track: economic time series → EconomicTokenizer
        Text track:      economic text → EconomicTextTokenizer
        Fusion:          cross-attention between tracks in the transformer

    For production, swap this out with a pretrained tokenizer
    (e.g., BERT's WordPiece or GPT's BPE) from HuggingFace.
    We implement a simple word-level tokenizer here for clarity.

    Economic text matters because:
    - Fed forward guidance is the primary monetary policy signal
    - Changes in language ("patient" vs "gradual" vs "expeditious")
      predict rate decisions months in advance
    - Market participants trade on the SEMANTICS of Fed speech
    """

    def __init__(self, vocab_size: int = 10000):
        self.vocab_size = vocab_size
        self.word2id: Dict[str, int] = {
            '[PAD]': 0, '[UNK]': 1, '[CLS]': 2, '[SEP]': 3, '[MASK]': 4
        }
        self.id2word: Dict[int, str] = {v: k for k, v in self.word2id.items()}
        self.is_fit = False

        # Economic sentiment lexicon — domain-specific vocabulary
        # Words with known directional signals in economic text
        self.hawkish_words = {
            'raise', 'tighten', 'restrictive', 'inflationary', 'overheat',
            'expeditious', 'forceful', 'vigilant', 'concern'
        }
        self.dovish_words = {
            'patient', 'gradual', 'accommodative', 'supportive', 'slack',
            'transitory', 'subdued', 'muted', 'ample'
        }

    def fit(self, texts: List[str]) -> "EconomicTextTokenizer":
        from collections import Counter
        words = []
        for text in texts:
            words.extend(self._tokenize(text))

        counter = Counter(words)
        # Reserve top vocab_size-5 spots for actual words
        for word, _ in counter.most_common(self.vocab_size - 5):
            if word not in self.word2id:
                idx = len(self.word2id)
                self.word2id[word] = idx
                self.id2word[idx] = word

        self.is_fit = True
        return self

    def _tokenize(self, text: str) -> List[str]:
        # Simple whitespace + punctuation tokenization
        import re
        tokens = re.findall(r"\b\w+\b", text.lower())
        return tokens

    def encode(self, text: str, max_len: int = 512) -> List[int]:
        tokens = ['[CLS]'] + self._tokenize(text)[:max_len-2] + ['[SEP]']
        return [self.word2id.get(t, self.word2id['[UNK]']) for t in tokens]

    def hawkish_score(self, text: str) -> float:
        """
        Returns a scalar in [-1, 1] measuring hawkish vs dovish tone.
        +1 = strongly hawkish (rate hike signal)
        -1 = strongly dovish (rate cut signal)
        Used as a feature in the multimodal fusion layer.
        """
        words = set(self._tokenize(text))
        h = len(words & self.hawkish_words)
        d = len(words & self.dovish_words)
        total = h + d
        if total == 0:
            return 0.0
        return (h - d) / total

"""
EconFormer — Main Entry Point
==============================
Run this file to execute the full pipeline:
    1. Generate synthetic economic data (or fetch from FRED)
    2. Fit tokenizer on training data
    3. Build EconFormer model
    4. Train with the composite loss
    5. Evaluate on held-out test data
    6. Generate economic scenarios

Usage:
    python main.py                    # full training run
    python main.py --mode demo        # quick demo (tiny model, 100 steps)
    python main.py --mode evaluate    # evaluate a saved checkpoint
    python main.py --mode generate    # generate economic scenarios

To use real FRED data:
    1. Get a free API key at: https://fred.stlouisfed.org/docs/api/api_key.html
    2. Set it in config.py: DATA_CFG.fred_api_key = "your_key_here"
"""

import tensorflow as tf
import numpy as np
import argparse
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import MODEL_CFG, TRAIN_CFG, DATA_CFG, ModelConfig, TrainingConfig, ECONOMIC_VARIABLES
from data.tokenizer import EconomicTokenizer
from data.pipeline import EconomicDataset
from model.transformer import EconFormer, create_econformer
from training.trainer import EconFormerTrainer
from evaluation.metrics import EconomicEvaluator


def run_demo():
    """
    Quick demo run — small model, 100 training steps.
    Verifies the full pipeline works on your machine before
    committing to a long training run.

    Target runtime: 2-5 minutes on M1/M2 Mac.
    """
    print("="*60)
    print("EconFormer — Demo Run")
    print("="*60)

    # ── 1. Tiny Config for Demo ───────────────────────────────────────
    demo_cfg = ModelConfig(
        d_model=64,    # Very small — just to verify pipeline
        n_heads=4,
        n_layers=2,
        d_ff=256,
        seq_len=24,    # 2 years of context
        n_bins=32,
        dropout_rate=0.0,  # No dropout for tiny model
    )
    demo_train_cfg = TrainingConfig(
        batch_size=8,
        max_steps=100,
        log_every=10,
        checkpoint_every=50,
        use_mixed_precision=False,  # Disable for demo stability
    )

    # ── 2. Data ───────────────────────────────────────────────────────
    print("\n[1/5] Generating economic data...")
    dataset = EconomicDataset(DATA_CFG, demo_cfg)
    train_data, val_data, test_data = dataset.prepare()
    print(f"  Train: {len(train_data)} months | Val: {len(val_data)} | Test: {len(test_data)}")

    # ── 3. Tokenizer ──────────────────────────────────────────────────
    print("\n[2/5] Fitting tokenizer...")
    tokenizer = EconomicTokenizer(demo_cfg)
    tokenizer.fit(train_data)
    print(f"  Vocabulary size: {tokenizer.total_vocab_size} tokens")
    print(f"  Variables: {len(ECONOMIC_VARIABLES)}")
    print(f"  Bins per variable: {tokenizer.n_bins}")

    # Test tokenizer round-trip
    sample = train_data[:5]
    encoded = tokenizer.encode(sample)
    decoded = tokenizer.decode(encoded)
    print(f"  Round-trip test — original[0,0]: {sample[0,0]:.4f} | decoded[0,0]: {decoded[0,0]:.4f}")

    # ── 4. Datasets ───────────────────────────────────────────────────
    print("\n[3/5] Building tf.data pipelines...")
    train_ds = dataset.make_tf_dataset(train_data, tokenizer, shuffle=True)
    val_ds   = dataset.make_tf_dataset(val_data,   tokenizer, shuffle=False)
    print("  ✓ Train and validation datasets ready")

    # ── 5. Model ──────────────────────────────────────────────────────
    print("\n[4/5] Building EconFormer...")
    model = create_econformer(tokenizer, demo_cfg)

    # ── 6. Training ───────────────────────────────────────────────────
    print("\n[5/5] Training (100 steps)...")
    trainer = EconFormerTrainer(model, demo_train_cfg, demo_cfg)
    trainer.train(train_ds, val_ds, resume=False)

    # ── 7. Quick Evaluation ───────────────────────────────────────────
    print("\n[Bonus] Quick evaluation...")
    test_tokens = tokenizer.encode(test_data)
    n_windows = len(test_data) - demo_cfg.seq_len
    test_windows = np.array([
        test_tokens[i:i+demo_cfg.seq_len]
        for i in range(0, n_windows, 5)
    ])

    evaluator = EconomicEvaluator(model, tokenizer, demo_cfg)
    metrics = evaluator.evaluate(test_windows[:20], test_windows[:20], n_forecast_steps=6)
    evaluator.print_report(metrics)

    # ── 8. Scenario Generation ────────────────────────────────────────
    print("\n[Scenario Generation]")
    print("Generating 5 economic scenarios for the next 6 months...")

    seed = tf.constant(test_windows[:1, :demo_cfg.seq_len-6, :], dtype=tf.int32)
    scenarios = model.generate_scenario(seed, n_steps=6, n_scenarios=5, temperature=0.8)
    scenario_values = tokenizer.decode(scenarios.numpy())

    print(f"\n  Next 6 months — 5 scenarios for {ECONOMIC_VARIABLES[0]} (GDP growth):")
    for s_idx, scenario in enumerate(scenario_values):
        vals = [f"{v:.2f}%" for v in scenario[:, 0]]
        print(f"  Scenario {s_idx+1}: {' → '.join(vals)}")

    # ── 9. Regime Detection ───────────────────────────────────────────
    print("\n[Regime Detection]")
    context = tf.constant(test_windows[:5], dtype=tf.int32)
    regime_probs = model.detect_regime(context)
    dominant = tf.argmax(regime_probs, axis=-1).numpy()
    print(f"  Current regime probabilities:")
    for i, probs in enumerate(regime_probs.numpy()):
        dom = np.argmax(probs)
        conf = probs[dom]
        print(f"  Window {i}: Regime {dom} ({conf:.1%} confidence)")

    print("\n✓ Demo complete!")
    print("\nNext steps:")
    print("  1. Get a FRED API key and set it in config.py")
    print("  2. Run python main.py --mode train for a full training run")
    print("  3. Scale up: increase d_model=256, n_layers=6 in config.py")

    return model, tokenizer


def run_training():
    """Full training run with production config."""
    print("="*60)
    print("EconFormer — Full Training")
    print("="*60)

    dataset = EconomicDataset(DATA_CFG, MODEL_CFG)
    train_data, val_data, test_data = dataset.prepare()

    tokenizer = EconomicTokenizer(MODEL_CFG)
    tokenizer.fit(train_data)
    tokenizer.save("./checkpoints/tokenizer.pkl")

    train_ds = dataset.make_tf_dataset(train_data, tokenizer, shuffle=True)
    val_ds   = dataset.make_tf_dataset(val_data,   tokenizer, shuffle=False)

    model   = create_econformer(tokenizer, MODEL_CFG)
    trainer = EconFormerTrainer(model, TRAIN_CFG, MODEL_CFG)
    trainer.train(train_ds, val_ds, resume=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EconFormer")
    parser.add_argument("--mode", choices=["demo", "train", "evaluate", "generate"],
                        default="demo", help="Run mode")
    args = parser.parse_args()

    # Set TensorFlow to use Apple Metal (M1/M2/M3) or CUDA if available
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        print(f"✓ GPU found: {gpus}")
    else:
        print("  No GPU found, using CPU (training will be slow)")

    if args.mode == "demo":
        run_demo()
    elif args.mode == "train":
        run_training()
    else:
        print(f"Mode '{args.mode}' coming soon. Running demo instead.")
        run_demo()

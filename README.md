# Offline RL procedural level generation (recovered project)

This package restores the project from the earlier conversation, including all twelve phases, the final procedural Phase 10 generator, the bottom-aligned Pygame game, and one runner per phase. It does not contain the original level corpus, saved model weights, or past experimental output files. It is a source-code recovery, not an exact disk backup.

## Quick start on Windows — play without the original dataset

1. Extract the ZIP and open a terminal in the `offline_rl_pcg` folder (the folder containing `run_phase10.py`).
2. Install Python 3.12 if necessary. Python 3.11–3.13 may also work with compatible dependencies.
3. Run these commands in PowerShell or Command Prompt:

```bat
python -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install numpy pygame
.venv\Scripts\python.exe setup_demo.py
.venv\Scripts\python.exe run_phase10.py
.venv\Scripts\python.exe run_phase12.py
```

`setup_demo.py` supplies synthetic tile metadata for a 16×200 level. It is deliberately separate from the original dataset and does not recreate original research results. The final Phase 10 uses procedural generation, so it does not require the trained PyTorch model for this quick start. Phase 11 is also available (`python run_phase11.py`) after generation.

### Game controls

- Left/right arrow or A/D: move.
- Space or Up: normal jump.
- Hold W or Shift while jumping: super jump.
- Reach the goal to complete a level; select **next level** to generate another.

## Full research pipeline with your original dataset

Place the original processed Mario `.txt` level files (one file per level, organized in subfolders if desired) under:

```text
data/raw/processed_levels/
```

Do not combine synthetic demo files and the real corpus. If you previously ran the demo, use a fresh extraction for real training, or remove the demo `outputs/` and any `data/raw/processed_levels/synthetic_demo/` folder first. The scripts recreate output directories automatically.

Install full dependencies:

```bat
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Then run:

```bat
.venv\Scripts\python.exe check_dataset.py
.venv\Scripts\python.exe run_all.py
.venv\Scripts\python.exe run_phase12.py
```

The full runner executes Phases 1–11 in separate Python processes and stops at the first error. The default training length is 40 epochs. To run individual phases, use `run_phase1.py` through `run_phase12.py`. For example, to resume from Phase 8 through 11:

```bat
.venv\Scripts\python.exe run_all.py --start 8 --end 11
```

Phase 7 is an independent tabular baseline and can be skipped with `--skip-baseline` if RAM is limited. Phases 3–5 still produce multiple large transition arrays. A full corpus with thousands of levels may require tens of GB of free disk space, substantial RAM, and considerable training time. A compatible CUDA-enabled PyTorch installation can accelerate training; CPU execution is supported.

## Phase map

| Phase | Purpose | Main output |
|---|---|---|
| 1 | Tile vocabulary and encoding | `outputs/phase1/tile_vocab.json` |
| 2 | Dataset splits | `outputs/phase2/{train,val,test}.npy`, `meta.json` |
| 3 | State/action formulation (15-column history) | `outputs/phase3/*_states.npy`, `*_actions.npy` |
| 4 | Offline transitions | `outputs/phase4/*_next_states.npy`, rewards, dones |
| 5 | Local reward design | `outputs/phase5/*_rewards.npy` |
| 6 | Level-level playability rewards | `outputs/phase6/*_rewards.npy`, scores |
| 7 | Frequency-based baseline | `outputs/phase7/baseline_level_*.txt` |
| 8 | IQL-style network initialization | `outputs/phase8/phase8_init.pt` |
| 9 | Offline RL training | `outputs/phase9/best_iql_model.pt`, `last_iql_model.pt` |
| 10 | Final procedural level generation | `outputs/phase10/gen_level_*.npy`, `.txt`, metadata |
| 11 | Evaluation and diversity metrics | `outputs/phase11/evaluation_report.json` |
| 12 | Pygame gameplay | Interactive game and runtime level files |

## Optional synthetic pipeline test

Use a separate fresh extraction, install full dependencies, then run:

```bat
.venv\Scripts\python.exe setup_demo.py --width 64 --training-data
.venv\Scripts\python.exe run_all.py --epochs 1
```

This makes 20 artificial levels to verify the pipeline mechanics. It is not a substitute for the original dataset or trained model.

## Important research limitation

The last Phase 10 version in the conversation no longer uses the trained IQL policy to generate final levels. The original training stages remain available, and earlier Phase 10 policy-related code is preserved in `archive/` for reference. Do not describe the active final generator as learned-policy generation or use its heuristic playability scores as proof that every platform is reachable with normal jumps. The earlier platform-spacing and jump-accessibility issues were not resolved by the last recorded revision. See `RECOVERY_NOTES.md`.

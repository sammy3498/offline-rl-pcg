# Recovery notes and verification

## Recovered and reconstructed source

- Phases 1–9 and 11 were reconstructed from the source text preserved in the original conversation, rather than copied byte-for-byte from the original files. Their core encoding, dataset, MDP, reward, baseline, IQL model, training, evaluation and output conventions were preserved.
- Phase 10 was reconstructed from the last complete code posted in chat (April 5, 2026), combined with the subsequent missing-constant fix: `CLUSTER_EXTRA_MIN=1` and `CLUSTER_EXTRA_MAX=2`. It retains that version's ground profile, main route, side platforms, coin and enemy logic. This is a recovery of the last available version, not a new layout redesign.
- Phase 12 is the surviving `phase12_fixed.py`, copied to `src/phase12.py`. It retains `YOFF=SCREEN_H-(H*TILE_SIZE)` for bottom-aligned drawing, collision rectangles, spawning and the goal.
- The earlier Phase 10 file variants in `archive/` are preserved as recovered, with their original defects. They are not part of the active import path.
- `config.py`, package init, `run_phase1.py`–`run_phase12.py`, `run_all.py`, `setup_demo.py`, `check_dataset.py`, requirements and documentation are reconstructed or new recovery support files. The original inventory script's exact contents were not available.

## Compatibility and resource changes

- Phases 3–5 use memory-mapped arrays and chunked writes to reduce peak memory use; file names, dtypes and state/action shapes are retained. Phase 7 uses compact state keys instead of Python tuples of tile IDs.
- Phases 8 and 9 share model definitions in `src/rl_models.py`, with the original network layer dimensions and checkpoint parameter keys. Training data is read on demand rather than duplicated into full tensors. `RL_EPOCHS` can override the original default of 40 epochs. The IQL-like update equations and hyperparameters remain the same.
- Phase 10 now uses a fresh random seed when no seed is supplied (explicit seeds still reproduce the layout), refuses unsupported custom width rather than silently ignoring it, and raises if the heuristic validation exhausts its attempts. The original version could return an unchecked fallback.
- Existing legacy heuristic evaluators in Phases 6, 10 and 11 do not simulate the Pygame player's real jump physics. In particular the normal jump speed of 10 px/frame with 0.5 gravity cannot reliably reach the final generator's 4–6 tile-high primary platforms from flat ground. There may also be limited tier variety. These design limitations are retained rather than silently presenting a new algorithm as the historical final code.

## Verification carried out

- All Python files passed syntax compilation.
- Phases 1–11 ran successfully in a separate temporary project with 20 synthetic 16×64 levels and one CPU training epoch. The run produced the expected training checkpoints, six generated levels and the Phase 11 evaluation report.
- Phase 3 memory-mapped output was compared to the original state-window construction and matched exactly on the test corpus. Phase 4 next-state shift and action placement were also checked.
- Generated 100 additional seeded levels on the synthetic metadata. All had continuous bottom ground, 2–4 ground tiles per column, the expected shape and passed the original heuristic playability check. This is not a guarantee of real-game reachability.
- Phase 12 passed syntax compilation; the Pygame graphical session was not launched because Pygame is not installed in the recovery environment. The full original corpus and 40-epoch training run were not tested.

## Not available in the conversation

The original processed level dataset, any original preprocessing scripts not shown in the conversation, trained model checkpoints, past output arrays, and original evaluation logs could not be recovered. `setup_demo.py` creates only explicitly synthetic data/metadata. No original research results are fabricated or included.

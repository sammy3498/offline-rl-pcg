# Final offline RL integration and evaluation update

## Install
Extract this ZIP into the existing project root, replacing files if asked. Do not rerun Phases 1–9. The Phase 12 file and assets are intentionally not included; the last wall/dash/grab update remains in place. Use that version of Phase 12 for the physics controller to work. The update expects the recovered project's shared `src/rl_models.py`, `outputs/phase2/meta.json`, `outputs/phase3/mdp_spec.json`, `outputs/phase8/arch_meta.json`, `outputs/phase9/best_iql_model.pt`, and the original Phase 2 `train.npy` and `test.npy` for evaluation. No new dependencies beyond NumPy, PyTorch and Pygame.

In Windows CMD:

```cmd
cd /d "C:\Users\samee\Downloads\offline_rl_pcg"
.venv\Scripts\activate.bat
python run_phase10.py
python run_phase11.py --samples 30 --candidates 8 --seed 20261207
python run_phase12.py
```

Phase 10 defaults to the trained actor. Use `python run_phase10.py --method procedural` to regenerate the old procedural control (then rerun default Phase 10 to play IQL-selected layouts). Existing generated game files will be replaced by Phase 10. The evaluation writes separate grids to `outputs/phase11/levels`, not the game files. Phase 12 loads the new generator version and calls it for subsequent levels. The old `mode` and `temp` arguments remain compatible; selection is deterministic for a specified seed and checkpoint, not temperature sampling.

For a quick check: `python run_phase11.py --samples 5 --candidates 4`. For the final report, rerun the 30-sample command (or use 100 for a larger experiment). Report files describe the latest run; older level files may remain in the levels subfolders if a subsequent run uses fewer samples. Use the JSON/CSV report's manifest, not folder counts. `--skip-physics` runs the structural and distribution metrics without the movement trial; do not use that flag for final physics evaluation. `--skip-init-control` omits the optional Phase 8 untrained control. The saved Phase 7 baseline is included if its generated files exist and have matching shape; no need to rerun the memory-heavy Phase 7.

## Evaluation design
The existing generator makes the same valid layouts as before, with all previous constraints unchanged. The policy network loads the actual Phase 9 `pi` weights from the best checkpoint (expected epoch 5). For each candidate level, its previous 15-column state predicts its next column. The mean log probability per tile is the score. The best of eight valid candidates is selected by default. The procedural control selects candidate zero from the same pool; the untrained policy control selects using the Phase 8 initial weights. This is constrained IQL actor reranking rather than direct RL rollout or a policy trained on current game mechanics. Scores are logged for all candidates and checkpoints are identified by SHA-256. The generated game layout will vary because the chosen candidate can change, but the original structural rules, textures, controls and physics remain untouched. This method does not establish superiority merely because its optimized score improves.

The geometry trial runs the real Phase 12 Player movement method using collision rectangles and a fixed forward controller that jumps or climbs. It omits enemies, bullets and dash. Success witnesses a geometrically feasible traversal using this controller; a failed trial is not proof that the level is impossible. The ground-contact fraction is controller-specific and not a human gameplay statistic. The old connected-air check is also reported separately. Other measurements include pairwise tile Hamming diversity, nearest sampled training grid Hamming distance, tile distribution and 2x2 pattern Jensen-Shannon distance from the held-out test dataset, structural validity, object counts, and paired bootstrap intervals. The untrained and trained candidate pools are identical. Phase 7 is a descriptive comparison, not a matched control. No training or evaluation results are bundled or fabricated.

## Output
- `outputs/phase11/evaluation_report.json`: full report, seed manifest, checkpoint hash, candidate scores, paired comparisons and per-level data.
- `outputs/phase11/comparison_summary.csv`: method-level comparison table.
- `outputs/phase11/per_level.csv`: individual observations.
- `outputs/phase11/PROJECT_REPORT.md`: methodology and actual measured results, saved training logs and limitations.
- `outputs/phase11/training_losses.svg`: training graph when usable saved loss records exist; missing legacy epochs are not filled in.
- `outputs/phase11/levels/`: selected grids and metadata, by method.

Add gameplay screenshots and human playtest observations to the report after playing. The checkpoint may rank layouts similarly to a random policy, and geometry performance may not improve. Report the measured outcome, including negative results.

## Backup
After closing training/generation/game windows, back up the entire project (except virtual environment, caches, .git and previous backups) to a separate drive:

```cmd
python backup_project.py "E:\RL_Project_Backups"
```

Replace E: with your real backup drive. The script checks available space and copies all datasets, outputs, code and assets. Full backup can be large due to the transition arrays. For a smaller checkpoint/code/report backup, use `python backup_project.py "E:\RL_Project_Backups" --essential-only`; this is not a full dataset backup. A fresh device can recreate the environment with `pip install -r requirements.txt`.

## Verification scope
The update was tested locally with synthetic 16x373 levels and synthetic compatible policy checkpoints, plus collision rectangle stand-ins for the actual Phase 12 player. The real checkpoint and dataset are only on the user's laptop. No claims about their actual experimental outcomes are made. Pygame is not installed in the packaging environment, so the live game and actual pygame-based evaluation must be run on the user's device.

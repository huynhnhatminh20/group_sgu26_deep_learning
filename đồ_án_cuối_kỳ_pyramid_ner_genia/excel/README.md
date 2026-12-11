# GENIA experiment workbook

Regenerate `GENIA_Experiments.xlsx` with:

```powershell
..\.venv-pyramid-isolated\Scripts\python.exe -X utf8 excel/update_workbook.py
```

The script reads the 31 locked configurations, GENIA V1 manifest, existing B0-42 and R0-42 histories, future `runs/results/<ID>/seed<seed>/` histories, and optional `network_debug.jsonl` files. It does not connect to Kaggle, W&B, or Excel. `openpyxl==3.1.5` is only needed by this offline script; training does not import it.

The workbook retains its original six sheets and adds `Run_Log` and `Architecture`. `Run_Log` records only observed run events: the two historical successes and future local `tracking_state.json` records (including FAILED or INTERRUPTED when present). Missing timestamps, errors, tracebacks and W&B IDs remain blank; the timestamp column, when populated, is the state file's filesystem update time in UTC. `Architecture` summarizes the existing B0, Basic, Full and 31-run variant flows from source code. Rebuilding the workbook refreshes these sheets from artifacts without editing official training output.

`COMPLETED` requires an observed history and checkpoint reference. Pending runs become `READY` only when `kaggle_preflight_evidence.json` records a PASS on the pinned final source SHA; otherwise they are `BLOCKED`. The two historical histories are 20 B0 epochs and 106 Pyramid Basic epochs. Empty metric cells for the other runs are intentional. Pyramid per-epoch learning rate is blank because its historical history did not record that value; the training code adjusts it by global step.

The offline [Network Debugging notebook](../notebooks/Network_Debugging_GENIA_V1.ipynb) displays the observed histories, diagnostic loss/predictions, gradient and weight norms, regularization/dropout checks, and regenerates this workbook. Its cells do not start an official training run.

For optional future step diagnostics, set `NETWORK_DEBUG=1` and optionally `NETWORK_DEBUG_EVERY=100` in the training process. JSONL scalar records are written beside checkpoints. The monitor is disabled by default, stores no tensors or credentials, and does not alter the 31 training commands. `excel/debug_diagnostics/` contains CPU-only one-sentence checks and is excluded from official run metrics.

The initial 100-step check used TRAIN sentence 42 (one protein inside a DNA span) and did not reach exact memorization. The controlled follow-up uses TRAIN rows 42 and 67, five typed gold spans, and the locked model settings. B0 and Full reached three consecutive exact `eval()` predictions by steps 261 and 351; Basic needed a 600-step cap and reached that criterion at step 538. The 400-step Basic result remains recorded as an intermediate FAIL. The workbook keeps these diagnostic results in `Network_Debug`, not `Training_History`, and never treats them as official run metrics.

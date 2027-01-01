# EnvSimBench Parity Fork (`parity` branch)

This fork of [`cookieApril/EnvSimBench`](https://github.com/cookieApril/EnvSimBench) (pinned upstream commit `efdb7ac4421b42a6b0ca1db69441138426adfbf5`) provides a reproducible, standalone Original-arm runner (`Evaluation/run_parity_original.py`) used for Harbor adapter parity experiments (`harbor-index/adapters#176`).

## Why a parity runner is needed alongside upstream `Evaluation/10.eval_model.py`

Upstream `Evaluation/10.eval_model.py` constructs the exact system/user prompts reproduced verbatim here, but cannot directly execute against modern OpenAI reasoning models (such as `gpt-5.4-mini-2026-03-17`) or verify deleted/dotted keys accurately because:

1. **Modern OpenAI API parameters**: Upstream `Evaluation/10.eval_model.py` hardcodes `temperature=0.0` (rejected by `gpt-5.4-mini-2026-03-17`) and lacks `reasoning_effort` and `max_completion_tokens` support.
2. **Upstream verifier bugs**:
   - **Deleted-key verification bug (55/400 samples)**: Upstream `apply_change(..., "delete")` removes keys, then the subsequent check (`if isinstance(cur, dict) and k in cur:`) fails on every `removed` entry because the key no longer exists.
   - **Dotted dictionary keys (2/400 samples)**: `translations["terms.of.service"]` and `technical_indicators["7203.T"]` / `trend_analysis_results["7203.T"]` split incorrectly on `.`.

`Evaluation/run_parity_original.py` preserves upstream `Evaluation/10.eval_model.py`'s **exact byte-identical system and user prompts**, supports modern OpenAI-compatible parameters (`--reasoning-effort`, `--max-completion-tokens`, optional `--temperature`), and reports **both**:
- `--verifier-mode corrected` (full post-state equality `pred_cfg == cfg_after` + dotted-key path support; 400/400 Oracle = 100%), and
- `--verifier-mode upstream` (unmodified upstream `Evaluation/10.eval_model.py:422-436` verification loop for transparent baseline comparison).

## Reproduction

```bash
export OPENAI_API_KEY="sk-..."

python Evaluation/run_parity_original.py \
  --data-file Benchmark/9.choice_final_combined-167env.json \
  --task-ids-file scope-task-ids.txt \
  --model gpt-5.4-mini-2026-03-17 \
  --reasoning-effort low \
  --max-completion-tokens 16384 \
  --out result_original_trial1.json
```

# llm-cv-tts

This repo isolates the code I implemented for **CV-TTS**: a small research extension to self-verify-and-refine test-time scaling for long-form reasoning.

The core idea is simple:

- Run `K` independent self-verification passes instead of trusting one verifier call.
- Accept a candidate by **verifier pass rate** instead of a single yes/no verdict.
- Optionally feed back only **majority-agreed critique locations** during refinement.
- Log per-round metrics and traces so false acceptance, disagreement, and refinement thrash are measurable.

## Files

- `tts_gen.py`: instrumented TTS loop with verifier ensembling, consensus critique localization, metrics, and round tracing.
- `test_cvtts.py`: pure unit tests for the aggregation logic.
- `experiments/run_grid.py`: runs the decisive verdict-only vs consensus-localized comparison.
- `experiments/aggregate_results.py`: summarizes run-level and round-level metrics.
- `experiments/answer_check.py`: lightweight answer extraction and grading for answer-verifiable tasks.
- `experiments/make_figs.py`: optional plotting helper.
- `experiments/data/smoke_answer.jsonl`: tiny dry-run input.

## Quick start

Run the unit tests:

```bash
python test_cvtts.py
```

Run the dry-run experiment harness:

```bash
python experiments/run_grid.py \
  --problems experiments/data/smoke_answer.jsonl \
  --out-dir runs/smoke \
  --dry-run

python experiments/aggregate_results.py runs/smoke
```

## Real-model use

Point `API_URL` at any OpenAI-compatible chat completions endpoint and set an API key if needed, then run:

```bash
python tts_gen.py /path/to/problem.txt \
  --dataset_name proofbench \
  --max_runs 1 \
  --parallel_runs 1 \
  --verify-samples 3 \
  --accept-threshold 0.5 \
  --consensus-bug-localization
```

Default behavior is preserved when `--verify-samples 1` and consensus localization is left off.

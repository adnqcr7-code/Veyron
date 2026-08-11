# Veyron Benchmark

The benchmark is deliberately separated into two tracks.

## Track A: controlled synthetic models

Veyron creates tiny checkpoints where the ground truth is known exactly. The analyzer receives only the weights.

This is the current automated test.

## Track B: real open models

For a real model, store ground truth in a separate private file and run Veyron without loading it.

Recommended fields:

- architecture
- layer count
- hidden size
- tokenizer family
- documented training objective
- documented training stages
- known training domains
- known parameter count

Do not treat undocumented dataset composition as ground truth.

## Metrics

Use:

- exact accuracy
- partial accuracy
- macro accuracy across properties
- confidence calibration
- false-positive rate
- unknown/rejection rate

A forensic system should be rewarded for saying "unknown" when evidence is insufficient.

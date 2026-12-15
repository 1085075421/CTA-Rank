# CTA-Rank

Transfer-guided augmentation screening and model selection for industrial defect detection.

This repository implements the decision stage of a detector search. It takes validation scores from an external training pipeline, ranks three-operation policies and selects one fully trained detector. It also measures how much performance is lost during screening and selection.

## Run locally

Python 3.10+ and the standard library are sufficient.

```sh
python example.py
python -m unittest -v
```

The example generates synthetic inputs. The repository contains no experimental records, images, weights or detector training pipeline. Reproducing benchmark numbers requires independently measured scores.

## Protocol

1. Measure the clean reference detector on each development condition. Pass a dictionary with exactly the ten keys in `cta_rank.CONDITIONS`. Use one consistent mAP scale throughout. The implementation orders conditions by increasing reference score because the clean-image score is shared across drops.
2. Call `plan(reference)`. The five hardest conditions yield ten pairs and ten triplets. IDs follow library order. In the pair protocol, each image stays clean with probability 1/2 or receives one of the two operations with probability 1/4 each. For a triplet each operation has probability 1/6.
3. Train each pair probe for 20 epochs externally. Evaluate it on all ten development conditions. For each pair and condition, subtract the reference score from the probe score. Pass these signed gains to `screen`. For a candidate triplet, sum its three pair gains in each column, then take the minimum over columns. Higher scores rank first.
4. Fully train the first three policies from the ordered result. Supply their ten-condition validation scores to `select`. The default maximizes the mean. The exploratory rank rule averages tied ranks and breaks remaining ties by mean and policy ID.
5. Freeze the choice before inspecting held-out performance. Only `evaluate` needs held-out scores. Its regret is relative to the supplied policy pool. A full census requires all 120 triplets. With only the three finalists, the pool regret is zero by construction and only selection loss is informative.

## Input contracts

Each row maps condition names to numeric values. Model IDs are the outer dictionary keys. Use `size=10` for a full pair matrix. Keep the same size in planning and screening.

| Method | Rows supplied to screen | Score |
| --- | --- | --- |
| clean | Empty dictionary | Negative sum of reference scores |
| single_worst | One gain row per retained operation | Minimum summed single gain |
| pair_worst | One gain row per pair | Minimum summed pair gain |
| pair_mean | One gain row per pair | Mean summed pair gain |
| additive_worst | One gain row per pair | Minimum after additive least-squares projection |
| direct_mean | Absolute validation scores per short-run triplet | Mean score |
| direct_min | Absolute validation scores per short-run triplet | Minimum score |
| direct_gain | Absolute validation scores per short-run triplet | Minimum gain over the reference |

`inspection_delta` reports the change in weighted errors per 100 image presentations relative to a baseline. Its miss cost is expressed in false-alarm units. Use counts obtained under the same matching protocol and confidence threshold.

A fixed number of short runs can have different wall times. Record training and development evaluation time separately for each method.

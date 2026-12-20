# How Deep Prefix Mean Credits Stay Informative in a Small Group

A synthetic six-step task with known per-action effects, used to show when per-sample return residuals give one action conflicting signs and how group size limits how deep child minus parent mean returns track the truth.

Inspired by Chen et al., PTGPO: Prefix Tree Group Policy Optimization (arXiv:2610.14737). This is a small toy illustration on synthetic data. It is not a reproduction of the paper,
it does not use the paper's data, and it says nothing about the paper's own results.

Project page: https://aarushkandukoori.github.io/prefix-credit-depth-toy-4737/

## Run it

    pip install numpy matplotlib
    python3 src/run_demo.py

It generates its own synthetic data with fixed seeds, runs in under a minute, prints a summary and writes
`results/results.json` and `results/figure.png`. Two runs give identical numbers.

## What it showed (synthetic data, one toy setup)

| result | value |
|---|---|
| Steps per action sequence | 6 |
| Sign conflict share, later weight 0 (fraction) | 0.1632 |
| Sign conflict share, later weight 1 (fraction) | 0.349 |
| Sign conflict share, later weight 3 (fraction) | 0.481 |
| Formula sign conflict share, later weight 1 (fraction) | 0.3473 |
| Correlation with truth, depth 0, group of 8 | 0.6829 |
| Correlation with truth, depth 3, group of 8 | 0.3759 |
| Correlation with truth, depth 0, group of 128 | 0.9743 |
| Correlation with truth, depth 3, group of 128 | 0.883 |
| Share of expanded edges, depth 3, group of 8 | 0.6082 |
| Share of expanded edges, depth 5, group of 8 | 0.2013 |
| Share of expanded edges, depth 5, group of 128 | 0.9823 |

- In this toy run, when later actions had no effect on the return, 0.163 of samples had a residual whose sign conflicted with the true first-action effect.
- As later actions mattered more, that conflict share rose to 0.349 at a later weight of 1.00 and to 0.481 at a later weight of 3.00.
- The large-group formula tracked the simulation closely (0.347 against 0.349 at a later weight of 1.00), with a small gap at the highest weight (0.493 against 0.481).
- With a group of 8, the correlation between child minus parent mean returns and the true increment fell from 0.68 at the first step to 0.26 at the last step, while the share of expanded edges fell from 1.00 to 0.20.
- With a group of 128, the correlation stayed between 0.97 and 0.78 across depths, and 0.98 of edges were still expanded at the last step.

## Limits

- This is a toy illustration on synthetic data the code generates, with an additive return, binary actions and one anchor state. It uses none of the paper's data or tasks.
- The numbers come from a single run of the script, so they carry simulation noise and no error bars are reported.
- It is not a test or reimplementation of the paper's method. It only illustrates the idea in a simple setting.

## Proposal

A one-page proposal for a small follow-up project is in `docs/proposal.pdf`.

## License

MIT. Made by Aarush Kandukoori, Carnegie Mellon University. Contact: akanduko@andrew.cmu.edu

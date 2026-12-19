# What is another training experiment worth?

**Elliott Lehrer · December 2026** · [Interactive replay](https://elliott-lehrer.elliott2045.chatgpt.site/experiment-replay.html)

A lab can spend its entire budget training a model with a familiar data recipe. Or it can train smaller models to try other recipes, leaving less compute for the final run. When does the search pay for itself?

I replayed that choice using [Ai2’s DataDecide results](https://huggingface.co/datasets/allenai/DataDecide-eval-results). At a budget of ten full 300M runs, spending about one of those units on ten 90M pilots gave two quite different answers.

| Starting recipe | Keep it | Keep it with the smaller final budget | Select with pilots | Net gain in points |
| --- | ---: | ---: | ---: | ---: |
| C4 | 53.61 | 52.56 | 55.86 | **+2.26** |
| DCLM-Baseline | 57.00 | 56.45 | 55.86 | **−1.14** |

With C4, finding a better recipe more than covered the lost training compute. With DCLM-Baseline the selection rule also picked worse recipes on average. Differences use unrounded scores.

Across the five budgets and nine nonzero pilot counts in the replay, the mean improved in all 45 comparisons starting with C4 and fell in all 45 starting with DCLM-Baseline. These comparisons reuse the same runs. I chose DCLM-Baseline as an example of a strong default with hindsight.

## Try it

Download [experiment-replay.html](experiment-replay.html) and open it in a browser. It works offline. Change the starting recipe, budget and number of pilots. The table shows unused compute when the archive has no checkpoint exactly at the spending limit.

## Reproduce it

The Python scripts use the [pinned results file](https://huggingface.co/datasets/allenai/DataDecide-eval-results/resolve/9919b5a0e61e57a85021263918fa82d6ceaee038/data/macro_avg-00000-of-00001.parquet) from Ai2. Download it once as results.parquet to reuse it, or omit the path and each command will fetch it in memory (139 MB). I tested this with Python 3.12.

```sh
python -m pip install -r requirements.txt
python datadecide_budget.py results.parquet --cap 10 --recipe C4
python datadecide_budget.py results.parquet --cap 10 --recipe DCLM-Baseline
python verify.py results.parquet
```

The verifier checks 1,300 scores and their fixed-recipe comparisons against the HTML, covering 25 starts plus a random start, five budgets and ten spending plans including zero pilots.

## What the replay measures

- One budget unit buys a full 300M run. Each 90M pilot costs about 0.102 units. At positive pilot counts the menu includes a new test of the default plus distinct alternatives drawn uniformly without replacement. A random start uses a uniform menu. The selection probabilities integrate over all such draws.
- Choose the strongest pilot on the other task families and score that choice on the held-out task at the last affordable 1B checkpoint. Both ARC tasks are held out together. Repeat across folds and average the ten task scores equally on a 0–100 scale. The selected recipe can differ across folds.
- Cross three pilot seeds with three final seeds. The nine combinations share runs. The reported range describes seed sensitivity.
- Only training compute is charged. The exercise leaves out staff time, evaluation costs, recipe development and delays. Generalization beyond these model sizes and recipes is an open question.

The training runs and benchmark measurements are from [Magnusson et al., DataDecide (ICML 2025)](https://proceedings.mlr.press/v267/magnusson25a.html). My contribution is the budget comparison, scoring code and interactive replay.

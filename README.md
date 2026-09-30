# Machine learning for selective medium optimization

Python code for training a gradient-boosted regression model on medium-composition
data and ranking candidate recipes by their predicted target-specific score.
It provides the **candidate-recommendation step** of an experiment-driven,
sequential medium-optimization workflow.

**日本語概要:** 30成分の培地組成と6菌株の事前計算済み評価スコアを用い、GBDTで候補培地のスコアを予測する研究用プログラムです。特徴重要度による探索成分の選定、候補組成の生成、分割処理による予測、上位候補のExcel出力を行います。出力をもとに実験条件を選び、得られた測定結果を追加してモデルを更新する逐次最適化を支援します。

## Research context

Associated work: *Machine learning guides sequential optimization of selective
bacterial growth media*, by Shuyang Zhang and Bei-Wen Ying.

The research problem is to select medium compositions that support the target
bacterium while accounting for selective growth relative to other bacteria.
This repository starts from an experimental table with precomputed `X_*` scores;
it does not calculate those scores from raw growth curves.

## Implementation highlights

- Supervised regression with scikit-learn's `GradientBoostingRegressor`.
- Feature-importance ranking to select the components varied during candidate generation.
- Configurable candidate grids with the other components fixed to a base recipe.
- Chunked prediction and retention of high-scoring candidates, without storing the full grid at once.
- Excel outputs for inspecting feature importance, selected components, and proposed recipes.
- Separate functions for loading, training, candidate generation, and prediction; a fixed random seed for repeatable runs.

## Repository contents

| File | Purpose |
| --- | --- |
| `Active_learning.py` | Configuration, GBDT training, candidate generation, ranking, and Excel export |
| `DATA.xlsx` | Medium-component features and precomputed scores for six bacterial targets |

Running the script also creates a `DATA.xlsx.pkl` cache and a `results/` directory.

## Included data

The supplied workbook contains one worksheet, `Sheet1`, with **1,120 observations
and 37 columns**:

| Columns | Contents | Role in the script |
| --- | --- | --- |
| 1 | `experiment id` | Record identifier; excluded from model features |
| 2-31 | 30 medium-component concentration columns | Input features |
| 32-37 | `X_As`, `X_Sa`, `X_Yb`, `X_Bs`, `X_Ec`, `X_Lp` | Precomputed target scores; one is selected per run |

There are **251 distinct composition vectors** in the table: 250 occur four times
each and one occurs 120 times. Rows represent observations, rather than distinct
medium recipes.

Component values use the units supplied by the experimental protocol and are
passed to the model unchanged. Preserve the column names and order when updating
the workbook: the current loader selects features by position using
`data.columns[1:31]`.

The `X_*` scores are used as provided and are not assumed to lie in [0, 1]. Higher
predicted scores receive higher priority.

## Quick start

Use Python 3.9 or newer. The verification run below used Python 3.12.14.

```bash
git clone https://github.com/shuyangzhang9-JoJo/Selective_medium_optimization.git
cd Selective_medium_optimization
python -m pip install pandas scikit-learn openpyxl
```

Keep `Active_learning.py` and `DATA.xlsx` together in the repository directory.

### Small run using the supplied data

The default search contains 100 million candidates. For a short execution check,
use this command instead; it varies 3 selected features across 3 levels, evaluates
**27 candidates**, and retains the best 10:

```bash
python -c "import Active_learning as al; al.CONFIG = al.Config(top_features_n=3, n_levels=3, top_results_n=10, chunk_size=10); al.main()"
```

Expected outputs under `results/run_YYMMDD/`, using the script's local date:

```text
feature_importance_X_Ec.xlsx
selected_top_3_features_X_Ec.xlsx
predicted_top_10_X_Ec.xlsx
```

This checks training, candidate generation, chunked prediction, and Excel export;
it is not a reproduction of the study's optimization performance.

### Research configuration

Edit the `Config` dataclass and `CONFIG = Config()` in `Active_learning.py` to
choose the target and search settings. Then run:

```bash
python Active_learning.py
```

With the defaults, 8 selected components each have 10 concentration levels, giving
`10 ** 8 = 100,000,000` candidates. Chunking limits the number held for prediction
at one time; runtime still depends on the total count. Choose the settings before
launching a full run.

## Configuration and search rules

| Setting | Default | Purpose |
| --- | --- | --- |
| `project_root` | Directory containing `Active_learning.py` | Workbook, cache, and results location |
| `input_excel` | `"DATA.xlsx"` | Training workbook filename |
| `target_column` | `"X_Ec"` | Score to model; choose one of the six `X_*` columns |
| `top_features_n` | `8` | Number of high-importance components varied in the grid |
| `top_results_n` | `1000` | Number of highest-scoring candidates retained |
| `n_levels` | `10` | Levels per selected component; must be at least 2 |
| `chunk_size` | `50000` | Candidate prediction batch size |
| `random_state` | `0` | Seed for row shuffling and model fitting |

For each selected component, `build_level_dict()` generates levels between the
observed minimum and **half the observed maximum**. All components currently use
linear spacing, as defined in `VAR_TYPES`. Components outside the selected set
remain at the concentrations in `BASE_MEDIUM`.

The model uses all rows with a non-missing target score. Feature importance is
obtained from that fitted model. Ranking uses the predicted score as a greedy
selection criterion.

## Using the outputs in a sequential experiment

1. Select a target score and fit the model to the current experimental data.
2. Inspect ranked recipes and select feasible conditions for the next experiment.
3. Compare candidates with previously measured recipes: the script does not
   automatically remove already-tested compositions.
4. Measure growth and calculate new target scores using the research protocol.
5. Append the component concentrations and scores to `DATA.xlsx`.
6. Delete `DATA.xlsx.pkl` after updating the workbook, then rerun to train on the
   updated data. The current loader prioritizes an existing cache.

The script implements model fitting and candidate recommendation. Laboratory
experiments, score calculation, and decisions about which candidates to test are
performed outside the script.

## Output interpretation and validation

| Output | Contents |
| --- | --- |
| `feature_importance_<target>.xlsx` | All 30 components and their feature importances |
| `selected_top_<n>_features_<target>.xlsx` | Components varied during candidate generation |
| `predicted_top_<n>_<target>.xlsx` | Candidate compositions and predicted scores in `predict` |

Predicted scores require experimental verification. Feature importance describes
the model and does not establish causal effects. Runs with the same date, target,
and output filenames overwrite previous files; retain copies when comparing runs.

The script currently has no held-out evaluation, cross-validation, or uncertainty
estimation. To evaluate generalization to new recipes, group rows by composition
before splitting them, keeping repeated observations of each recipe in one fold.

## Verification environment

A small run on the supplied workbook used 3 selected features, 3 levels, a chunk
size of 10, and 10 retained candidates. It checked all 27 candidates, descending
score order, component columns, and the three Excel outputs.

Environment: Python 3.12.14, pandas 2.2.3, scikit-learn 1.8.0, and openpyxl 3.1.5.
NumPy 2.3.5 was present as a scikit-learn dependency. This execution check does not
provide a predictive-accuracy benchmark.

## Related project and maintainer

For growth-parameter extraction from OD600 time series, see
[growth-curve-six-bacteria](https://github.com/shuyangzhang9-JoJo/growth-curve-six-bacteria).

Maintainer: Shuyang Zhang, University of Tsukuba.

This repository currently has no `LICENSE` file specifying reuse terms.

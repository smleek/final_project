## Setup 

### System requirements: 
* Python 3.11.5
* uv package and environment manager
* Git
* Jupyter-compatible notebook editor (e.g. VSCode)

### Clone repository 

```
git clone https://github.com/smleek/final_project.git
cd final_project
```

### Set up Python environment 

```
uv python install 3.11.5
uv sync --locked
```

### Input data

Use [`cleaned_animes.csv`](../data_and_cleaning/cleaned_animes.csv), which is included in the repository. 

## Run Commands

The main code and results are contained in [`experiment.ipynb`](../final_GGOS/experiment.ipynb). To reproduce from the CLI: 

```
uv run --with nbconvert jupyter nbconvert \
    --to notebook \
    --execute experiment.ipynb \
    --output experiment_executed.ipynb \
    --ExecutePreprocessor.timeout=-1
```

Alternatively, open [`experiment.ipynb`](../final_GGOS/experiment.ipynb), select the included ```.venv``` Python environment as the kernel, and execute the cells sequentially. 

The notebook performs the following operations:

1. Load the cleaned anime dataset and encode genre labels.

2. Partition the data into training, validation, and test sets using iterative multilabel stratification.

3. Apply TF-IDF vectorization and Truncated SVD.

4. Fit baseline logistic regression, class-weighted logistic regression, SMOTE, and Global Gaussian Oversampling models.

5. Select hyperparameters using validation macro-F1.

6. Evaluate the selected models on the held-out test data.

7. Summarize classification performance across three random seeds.

## Expected Results

The experiment uses 10,523 anime observations and 20 genre labels, and evaluates performance across three different random seeds.


| Method | Macro-F1 Mean | Macro-F1 SD | Micro-F1 Mean | Micro-F1 SD |
|---|---:|---:|---:|---:|
| Logistic regression | 0.300152 | 0.001238 | 0.430963 | 0.001155 |
| Weighted logistic regression | 0.370687 | 0.003820 | 0.465533 | 0.003348 |
| SMOTE | 0.392557 | 0.007033 | 0.525868 | 0.004051 |
| Global Gaussian Oversampling | 0.385380 | 0.010357 | 0.520307 | 0.018157 |

Global Gaussian Oversampling improved mean macro-F1 by 28.40% and mean micro-F1 by 20.73% relative to unweighted logistic regression. Although SMOTE achieved the highest mean test macro-F1 and micro-F1, Global Gaussian Oversampling achieved comparable observed performance and outperformed both logistic regression baselines.

### Interpretation

Although Global Gaussian Oversampling outperformed SMOTE in our preliminary investigation, this advantage did not persist under our revised experimental framework. Both oversampling methods improved in absolute classification performance, but SMOTE experienced a greater improvement.

One possible explanation is that our preliminary investigation required complete class balancing, which resulted in excessive generation of synthetic observations for underrepresented genres. Global Gaussian Oversampling may have been more robust to this aggressive oversampling because synthetic observations were concentrated around the minority-class mean rather than generated through local interpolation as in SMOTE. In our revised experiment, partial oversampling and limits on synthetic observation generation may have mitigated some of the disadvantages experienced by SMOTE in our initial work. 

Nevertheless, the revised experiment provides a more rigorous evaluation of both methods and demonstrates that Global Gaussian Oversampling remains a competitive alternative to SMOTE.
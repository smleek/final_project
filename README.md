## STAT 486 Final Project

### Global Gaussian Oversampling: An Attempt at Improvement on SMOTE for Multi-Label Text Classification

For a comprehensive overview of our project, see [`report.md`](report.md). 

## Reproduction Instructions 

Complete code and results are available in [`experiment.ipynb`](final_GGOS/experiment.ipynb), and the required dataset [`cleaned_animes.csv`](data_and_cleaning/cleaned_animes.csv) is available in the repository as well. 

### Setup and Reproduction 

#### System requirements: 
* Python 3.11.5
* uv package and environment manager
* Git
* Jupyter-compatible notebook editor (e.g. VSCode)

#### Clone repository 

```
git clone https://github.com/smleek/final_project.git
cd final_project
```

#### Set up Python environment 

```
uv python install 3.11.5
uv sync --locked
```

#### Input data

Use [`cleaned_animes.csv`](data_and_cleaning/cleaned_animes.csv), which is included in the repository. 

#### Run Commands

The main code and results are contained in [`experiment.ipynb`](final_GGOS/experiment.ipynb). To reproduce from the CLI: 

```
uv run --with nbconvert jupyter nbconvert \
    --to notebook \
    --execute final_GGOS/experiment.ipynb \
    --output experiment_executed.ipynb \
    --ExecutePreprocessor.timeout=-1
```

Alternatively, open [`experiment.ipynb`](final_GGOS/experiment.ipynb), select the ```.venv``` Python environment created by ```uv sync``` as the kernel, and execute the cells sequentially. 

The notebook performs the following operations: 

1. Load the cleaned anime dataset and encode genre labels.

2. Partition the data into training, validation, and test sets using iterative multilabel stratification.

3. Apply TF-IDF vectorization and Truncated SVD.

4. Fit baseline logistic regression, class-weighted logistic regression, SMOTE, and Global Gaussian Oversampling models.

5. Select hyperparameters using validation macro-F1.

6. Evaluate the selected models on the held-out test data.

7. Summarize classification performance across three random seeds.

### Expected Results 

The experiment uses 10,523 anime observations and 20 genre labels, and evaluates performance across three different random seeds.

| Method | Macro-F1 Mean | Macro-F1 SD | Micro-F1 Mean | Micro-F1 SD |
|---|---:|---:|---:|---:|
| Logistic regression | 0.300152 | 0.001238 | 0.430963 | 0.001155 |
| Weighted logistic regression | 0.370687 | 0.003820 | 0.465533 | 0.003348 |
| SMOTE | 0.392557 | 0.007033 | 0.525868 | 0.004051 |
| Global Gaussian Oversampling | 0.385380 | 0.010357 | 0.520307 | 0.018157 |

Global Gaussian Oversampling improved mean macro-F1 by 28.40% and mean micro-F1 by 20.73% relative to unweighted logistic regression. Although SMOTE achieved the highest mean test macro-F1 and micro-F1, Global Gaussian Oversampling achieved comparable observed performance and outperformed both logistic regression baselines.

### Known Gaps and Limitations

Although Global Gaussian Oversampling outperformed SMOTE in our preliminary investigation, this advantage did not persist under our revised experimental framework. Both oversampling methods improved in absolute classification performance, but SMOTE experienced a greater improvement.

One possible explanation is that our preliminary investigation required complete class balancing, which resulted in excessive generation of synthetic observations for underrepresented genres. Global Gaussian Oversampling may have been more robust to this aggressive oversampling because synthetic observations were concentrated around the minority-class mean rather than generated through local interpolation as in SMOTE. In our revised experiment, partial oversampling and limits on synthetic observation generation may have mitigated some of the disadvantages experienced by SMOTE in our initial work. 

Nevertheless, the revised experiment provides a more rigorous evaluation of both methods and demonstrates that Global Gaussian Oversampling remains a competitive alternative to SMOTE.

## Other Repository Information 

The sections below are part of checkpoints throughout the project timeline. Original checkpoint files are stored in [`checkpoints`](checkpoints). 

The most recent GGOS iteration is available in [`final_GGOS`](final_GGOS), and the needed data and cleaning files are available in [`data_and_cleaning`](data_and_cleaning). Other development is contained in [`initial_GGOS`](initial_GGOS) and [`MLSMOTE`](MLSMOTE). 

## MLSMOTE Investigation - November 19, 2026

Evidence and Interpretation Checkpoint 

## Evidence so far

We tried using MLSMOTE to account for the multiple labels found in our dataset. The idea was that MLSMOTE would use the multilabel structure when creating synthetic observations and could improve performance relative to oversampling methods that do not account for multiple labels.

We initially tried a version of MLSMOTE from GitHub. It did not fully align with the MLSMOTE paper by Charte et al. (2015): rather than creating separate neighbor bags for each minority label, `get_minority_instance()` grouped observations containing any tail label into one combined minority pool and then oversampled from that pool. In our comparison, standard MLSMOTE and Gaussian MLSMOTE both produced lower macro F1 and micro F1 than the baseline.

We then rewrote MLSMOTE so that each minority label would have its own neighbor bag rather than sharing one combined minority pool. This implementation in [mlsmote_updated.py](MLSMOTE/mlsmote_updated.py) is more closely aligned with Charte et al.'s Algorithms 1 and 2. The adapted version generated 282 synthetic observations and reduced MeanIR from 12.6823 to 8.3767, but it still scored lower than baseline: 0.257564 macro F1 versus 0.260124, and 0.519653 micro F1 versus 0.520970.

Oversampling changed the training counts for several labels, but the smallest minority labels remained at zero test F1. For example, Erotica increased from 40 to 85 training observations, Girls Love from 60 to 120, Boys Love from 89 to 202, and Gourmet from 93 to 186; each remained at 0.0000 test F1. Training F1 changed for several majority and less-extreme labels as well, including a 0.013795 improvement for Drama and a 0.032917 decline for Avant Garde.

The revised implementation increased macro precision slightly, from 0.397094 to 0.398497, while macro recall decreased from 0.240924 to 0.236890. Thus, predictions became slightly more conservative, rather than simply unchanged.

## Interpretation and next steps

We are considering returning to the initial global-Gaussian oversampling approach separately from MLSMOTE because MLSMOTE has not improved predictive accuracy in our multilabel experiments. The notebook comparisons suggest that neighbor-based oversampling did not make the smallest minority genres learnable, so we will test whether representation changes, label thresholds, or class weighting have more effect than the oversampling design.

Code is available in [`mlsmote_updated.py`](MLSMOTE/mlsmote_updated.py), [`mlsmote_gaussian_initial.ipynb`](MLSMOTE/mlsmote_gaussian_initial.ipynb), and [`mlsmote_gaussian_final.ipynb`](MLSMOTE/mlsmote_gaussian_final.ipynb).


## Working Investigation - November 12, 2026

### Working code and evidence

Our attempts to provide an alternative to SMOTE that is more distributionally-aware and increases Macro-F1 Score are detailed below. 

### Inputs, Steps, and Command

The inputs for the investigation were the cleaned anime dataset, which was vectorized via TF-IDF and reduced to 100 components using Truncated SVD. Multilabel binarization was also applied to the 21 genres. 

### Reproduction Command 

This command should be executed within the notebook after executing the entire notebook in order to ensure all required functions have been defined and packages have been imported. 

``` {python}
pred_global = fit_oversampled_model(X_train_svd, X_test_svd, y_train, method="global", alpha=0.5)
```

### Results

Using the cleaned dataset [`cleaned_animes.csv`](data_and_cleaning/cleaned_animes.csv) from the past checkpoint, we were able to compare SMOTE and global gaussian oversampling on the data. Both SMOTE and global gaussian oversampling improved the macro f1 score while decreasing the Micro F1 score, but global oversampling was an improvement over SMOTE in both scores. 

### Performance
| Method  | Macro F1 | Micro F1
| ------------- |:-------------:|:--------------|
| Baseline (no oversampling)      | 0.244349     | 0.51008
| SMOTE      | 0.252019      | 0.31472
| Global Gaussian Oversampling      | 0.297903     | 0.35897


The code can be found in [`classifying.ipynb`](initial_GGOS/classifying.ipynb). The functions of note are ```fit_oversampled_model``` and ```global_oversample```. 

## Next Steps

One limitation seen with global gaussian oversampling has been that extremely small classes (with only one or two observed points) are quite oversampled. Because they have so few points, the information we are heavily extrapolating which could lead to extreme overfitting. This is an inherent limitation of unequal class sizes, but that both SMOTE and our adaptation do not effectively deal with.

Our oversampling method has performed marginally better than SMOTE, which is an exciting accomplishment for us. However, both gaussian oversampling and SMOTE performed poorly in micro-f1 scores when compared to the baseline. This may have to do with our setup or even the dataset itself. We will continue to investigate this further. 

While global gaussian oversampling has produced favorable results, we feel that there is a lot of optimization left to be done on this technique, and we hope to find a way to distinguish this technique from the existing literature on global gaussian oversampling. 

The multi-label aspect of the data is also something we are considering further. Because our dataset has multiple labels attached to most inputs, we are considering switching to a dataset that is still a multi-class classification problem but has only one label per input. We’d also like to investigate whether combining global gaussian oversampling with MLSMOTE (Multi-label SMOTE) improves performance. 

## Data Checkpoint - November 5, 2026

### Data

The data was obtained from https://www.kaggle.com/datasets/battos/myanimelist-animes. We cleaned the data by removing duplicates and missing synopses. See the cleaned dataset at  [`cleaned_animes.csv`](data_and_cleaning/cleaned_animes.csv). 

Regarding cleaning and preprocessing, which was done in [`cleaning.ipynb`](data_and_cleaning/cleaning.ipynb), we care mainly about the ```title_english```, ```synopsis```, and ```genres``` fields, so we selected those. We removed any rows with null values for ```synopsis``` and ```genres```.

### Evaluation plan

We will use synopsis and the title as predictor variables. We will vectorize the text. Using SMOTE we will attempt to classify the genres. We will then evaluate the same data using our modified SMOTE model for unbalanced classes and compare performance. To avoid data leakage, we will split train and test sets before standardizing or fitting a model.

### First runnable result

What we ran: We trained a logistic regression model to guess an anime’s genres from its synopsis, once on the normal data and once on data upsampled with SMOTE. As we expected, the SMOTE model did better: it scored a weighted F1 of 0.3702, compared with 0.2761 without SMOTE.

Where: [`applying_SMOTE.ipynb`](initial_GGOS/applying_SMOTE.ipynb).

Next: We plan to build our own version of SMOTE that creates new samples in a different way. One idea is to use a weighted average of the class instead of SMOTE’s nearest neighbors. But we plan to come up with better ways.


## Project Proposal - October 27, 2026

Please see [`project-plan.md`](checkpoints/project-plan.md) for a more detailed project plan. 

We want to investigate an alternative to SMOTE (Synthetic Minority Over-sampling Technique) that incorporates more variability into data without exacerbating data imbalance issues. 

SMOTE is a widely used oversampling technique that helps to adjust for data that does not fully encompass the possibilities of the real world, or to help models learn characteristics of minority classes. However, this approach primarily generates observations along local line segments and may not adequately capture the broader variability of a minority class. We want to investigate whether incorporating global class-level information can improve classification performance while avoiding excessive overlap between classes. Our results could help clarify when global distribution-based oversampling is useful compared with local interpolation and improve classification on minority classes.

While we think that our new method might be able to improve macro F1-score relative to standard SMOTE, it’s possible that our proposed framework could make inferences that are wholly incorrect. We hope to create a method that maintains the accuracy seen in SMOTE, but reduces some of the drawbacks created by oversampling and introducing extra variability.

To assess our model, we will work with the Kaggle anime synopsis dataset at https://www.kaggle.com/datasets/battos/myanimelist-animes. This dataset is available for use under the MIT license.


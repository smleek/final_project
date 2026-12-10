# STAT 486 Project Plan

See [`project-plan.md`](checkpoints/project-plan.md) for further details. 


## Reproduction Instructions - December 3, 2026

See [`reproduction-draft.md`](checkpoints/reproduction-draft.md) for a more thorough explanation of the results from our most recent experiment. 

Complete code and results are available in [`experiment.ipynb`](experiment.ipynb), and the required dataset [`cleaned_animes.csv`](data_and_cleaning/cleaned_animes.csv) is available in the repository as well. 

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
    --execute experiment.ipynb \
    --output experiment_executed.ipynb \
    --ExecutePreprocessor.timeout=-1
```

Alternatively, open [`experiment.ipynb`](final_GGOS/experiment.ipynb), select the included ```.venv``` Python environment as the kernel, and execute the cells sequentially. 

### Main Results 


| Method | Macro-F1 Mean | Macro-F1 SD | Micro-F1 Mean | Micro-F1 SD |
|---|---:|---:|---:|---:|
| Logistic regression | 0.300152 | 0.001238 | 0.430963 | 0.001155 |
| Weighted logistic regression | 0.370687 | 0.003820 | 0.465533 | 0.003348 |
| SMOTE | 0.392557 | 0.007033 | 0.525868 | 0.004051 |
| Global Gaussian Oversampling | 0.385380 | 0.010357 | 0.520307 | 0.018157 |

Global Gaussian Oversampling improved mean macro-F1 by 28.40% and mean micro-F1 by 20.73% relative to our baseline of unweighted logistic regression. Although SMOTE achieved the highest mean test macro-F1 and micro-F1, Global Gaussian Oversampling achieved comparable observed performance and outperformed both logistic regression baselines.

### Known Gaps and Limitations

Although Global Gaussian Oversampling outperformed SMOTE in our preliminary investigation, this advantage did not persist under our revised experimental framework. Both oversampling methods improved in absolute classification performance, but SMOTE experienced a greater improvement. We hope to close this gap through further development of our Global Gaussian Oversampling method. 

## MLSMOTE Investigation - November 19, 2026

See [`evidence_and_interpretation.md`](checkpoints/evidence_and_interpretation.md) for more details on this checkpoint. 

MLSMOTE is an iteration on SMOTE that was published in 2015 specifically for multi-label data. We thought this might be a way to improve the performance of our SMOTE alternative, so we combined global gaussian oversampling with MLSMOTE. We tested standard and paper-aligned MLSMOTE, plus Gaussian MLSMOTE, on our multilabel dataset. MLSMOTE did not improve predictive performance over the baseline, so we will not be incorporating it into the final product. 

See [`evidence_and_interpretation.md`](checkpoints/evidence_and_interpretation.md) for results and interpretation. Code is available in [`mlsmote_updated.py`](MLSMOTE/mlsmote_updated.py), [`mlsmote_gaussian_att2.ipynb`](MLSMOTE/mlsmote_gaussian_att2.ipynb), and [`mlsmote_gaussian.ipynb`](MLSMOTE/mlsmote_gaussian.ipynb).


## Working Investigation - November 12, 2026

Please see [`working_investigation.md`](checkpoints/working_investigation.md) for a more detailed overview of our efforts. Code for this checkpoint can be found in [`classifying.ipynb`](initial_GGOS/classifying.ipynb).


## Data Checkpoint - November 5, 2026

### Data

The data was obtained from https://www.kaggle.com/datasets/battos/myanimelist-animes. We cleaned the data by removing duplicates and missing synopses. See the cleaned dataset at  [`cleaned_animes.csv`](data_and_cleaning/cleaned_animes.csv). 

Regarding cleaning and preprocessing, which was done in [`cleaning.ipynb`](cleaning.ipynb), we care mainly about the ```title_english```, ```synopsis```, and ```genres``` fields, so we selected those. We removed any rows with null values for ```synopsis``` and ```genres```.

### Evaluation plan

We will use synopsis and the title as predictor variables. We will vectorize the text. Using SMOTE we will attempt to classify the genres. We will then evaluate the same data using our modified SMOTE model for unbalanced classes and compare performance. To avoid data leakage, we will split train and test sets before standardizing or fitting a model.

### First runnable result

What we ran: We trained a logistic regression model to guess an anime’s genres from its synopsis, once on the normal data and once on data upsampled with SMOTE. As we expected, the SMOTE model did better: it scored a weighted F1 of 0.3702, compared with 0.2761 without SMOTE.

Where: [`applying_SMOTE.ipynb`](initial_GGOS/applying_SMOTE.ipynb).

Next: We plan to build our own version of SMOTE that creates new samples in a different way. One idea is to use a weighted average of the class instead of SMOTE’s nearest neighbors. But we plan to come up with better ways.


## Project Proposal - October 27, 2026

We want to investigate an alternative to SMOTE (Synthetic Minority Over-sampling Technique) that incorporates more variability into data without exacerbating data imbalance issues. 

SMOTE is a widely used oversampling technique that helps to adjust for data that does not fully encompass the possibilities of the real world, or to help models learn characteristics of minority classes. However, this approach primarily generates observations along local line segments and may not adequately capture the broader variability of a minority class. We want to investigate whether incorporating global class-level information can improve classification performance while avoiding excessive overlap between classes. Our results could help clarify when global distribution-based oversampling is useful compared with local interpolation and improve classification on minority classes.

While we think that our new method might be able to improve macro F1-score relative to standard SMOTE, it’s possible that our proposed framework could make inferences that are wholly incorrect. We hope to create a method that maintains the accuracy seen in SMOTE, but reduces some of the drawbacks created by oversampling and introducing extra variability.

To assess our model, we will work with the Kaggle anime synopsis dataset at https://www.kaggle.com/datasets/battos/myanimelist-animes.


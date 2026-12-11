# Global Gaussian Oversampling: An Attempt at Improvement on SMOTE for Multi-Label Text Classification

**Team:** Sujin Leek, Brayden Humpherys, Alyssa Wilson

**Route:** A: develop something new

**Repository:** https://github.com/smleek/final_project


## Why we chose this project

A common problem in machine learning classification is that there are more observations available for one class than another. This leads to stronger classification of one class and misleading metrics. To mitigate this issue, there are myriad oversampling techniques that seek to improve minority class performance.

SMOTE (Synthetic Minority Over-sampling Technique) is one oversampling method often used for these situations, and is common in text classification scenarios. However, SMOTE generates synthetic observations by generating a new point between two neighboring minority class observations, which could limit the variability of generated data. SMOTE also uses nearest neighbors as part of its data generation, making it computationally expensive.

Our research question was: Could we improve upon SMOTE by implementing global class level information to generate more varied synthetic observations? We wanted to develop and evaluate an alternative oversampling method that could improve classification of imbalanced data. Specifically, we hoped to improve macro F1-score.

## What we planned and what we did

After some thought, we came up with a method we called Global Gaussian Oversampling (GGOS), which calculates a multivariate normal distribution for each class, then samples from that distribution to create a new observation. 

### Dataset

The data we worked with for this project was a comprehensive anime genre classification dataset gathered from MyAnimeList and obtained via [Kaggle](https://www.kaggle.com/datasets/battos/myanimelist-animes). Original data includes title, synopsis, broadcast details, genres, production studios, user scores, and engagement metrics. The final analysis used [`cleaned_animes.csv`](data_and_cleaning/cleaned_animes.csv); the cleaning decisions are documented in [`cleaning.ipynb`](data_and_cleaning/cleaning.ipynb).

Our goal was to use title and synopsis to predict genres. Each anime was assigned at least one genre, and usually more. An example observation is as follows:

**Title**: Cowboy Bebop

**Synopsis**: Crime is timeless. By the year 2071, humanity has expanded across the galaxy, filling the surface of other planets with settlements like those on Earth. These new societies are plagued by murder, drug use, and theft, and intergalactic outlaws are hunted by a growing number of tough bounty hunters. Spike Spiegel and Jet Black pursue criminals throughout space to make a humble living. Beneath his goofy and aloof demeanor, Spike is haunted by the weight of his violent past. Meanwhile, Jet manages his own troubled memories while taking care of Spike and the Bebop, their ship. The duo is joined by the beautiful con artist Faye Valentine, odd child Edward Wong Hau Pepelu Tivrusky IV, and Ein, a bioengineered Welsh corgi. While developing bonds and working to catch a colorful cast of criminals, the Bebop crew's lives are disrupted by a menace from Spike's past. As a rival's maniacal plot continues to unravel, Spike must choose between life with his newfound family or revenge for his old wounds.

**Genres**: Action, Sci-Fi

With strong data imbalance, it was clear that oversampling would be an important part of a good classifier for this dataset. For example, Comedy genre had 3,417 observations, while the Erotica genre only had 50. This is the imbalance that can make it hard to classify rare genres. Another challenge was that each anime could have multiple genres, or classes. This made this problem a multi-label classification problem.

The imbalance across all genres is shown in [`genre_counts.png`](data_and_cleaning/genre_counts.png). Our [`macro_vs_micro.png`](data_and_cleaning/macro_vs_micro.png) figure explains why we emphasized macro-F1: micro-F1 gives substantially more influence to labels with many observations, while macro-F1 weights each genre equally.

### Motivation and project path

Our motivation was to use oversampling to improve text classification, specifically for rare genres. As mentioned above, we believe the standard methods of using SMOTE has some limitations. SMOTE lacks variation in the generated data, is computationally expensive because of its use of nearest neighbors, and could have privacy concerns if all data points are needed to create new data. These all contribute to our motivation of creating an alternative to SMOTE that is more variable, efficient, and doesn’t rely on nearest neighbors.

We first established a baseline classification pipeline using:

* TF-IDF to convert titles and synopses into numerical features


* Truncated SVD: reduced the dimensionality of the text


* Logistic regression as a classifier to predict each genre


We evaluated performance using macro F1 and micro F1 scores. Macro F1 was our main target because it gives equal weight to each genre, making it super useful for evaluating minority class predictive performance.

Our proposed alternative was Global Gaussian Oversampling (GGOS). Rather than relying on local neighbors, GGOS uses global class-level statistics to generate synthetic observations. For each minority class, GGOS calculates the mean and standard deviation of its features, then samples new observations from a gaussian distribution. Our hypothesis was that this approach would introduce greater variability than SMOTE and possibly improve minority class classification (measured by macro F1 score). The implementation is in [`experiment.ipynb`](final_GGOS/experiment.ipynb).

This class-level Gaussian distribution was parameterized as follows: 

**Mean vector**: $`\hat{\boldsymbol{\mu}}_c =\frac{1}{n_c}\sum_{\mathbf{x}_i\in X_c}\mathbf{x}_i`$

**Feature-wise standard deviation**: $`\hat{\sigma}_{cj} =\sqrt{\frac{1}{n_c}\sum_{\mathbf{x}_i\in X_c} (x_{ij}-\hat{\mu}_{cj})^2}`$

**Diagonal covariance matrix**: $D_c=\mathrm{diag} \left(\max(\hat{\boldsymbol{\sigma}}_c,10^{-6})\right)$

**New observation generation**: $`\tilde{\mathbf{x}}_c\sim \mathcal{N}_p\left( \hat{\boldsymbol{\mu}}_c, \alpha^2D_c^2 \right)`$


### Initial results: SMOTE vs Global Gaussian Oversampling

Our first experiment used an 80/20 train/test split to compare a baseline of no oversampling, SMOTE, and GGOS, with the below results. 


### Performance
| Method  | Macro F1 | Micro F1
| ------------- |:-------------:|:--------------|
| Baseline (no oversampling)      | 0.244349     | 0.51008
| SMOTE      | 0.252019   | 0.31472
| Global Gaussian Oversampling      | 0.297903     | 0.35897

The preliminary comparison was run in [`classifying.ipynb`](initial_GGOS/classifying.ipynb).

With a strong result from GGOS, we decided to proceed with our framework. 

## Challenges and decisions along the way

### Setback: MLSMOTE

Because our initial comparisons did not account for the multi-label aspect of the data, we decided to incorporate Multi-label SMOTE, which was a technique published in 2015. MLSMOTE extends SMOTE to multi-label classification by identifying minority labels using an imbalance ratio, finding nearest neighbors for observations containing those minority labels, and generating synthetic features through interpolation as in SMOTE. Synthetic labels are assigned if more than 50% of observations in the neighborhood have that label, allowing the synthetic observation to have multiple labels while preserving some of the local relationships between genres. 

Unfortunately, better label balance did not translate into better predictive performance.
We initially implemented an existing version of MLSMOTE from Github (see References), but found that it combined observations from all minority labels into one neighbor pool. This wasn't fully consistent with the original paper, which creates separate neighbor bags for each minority label. We rewrote the implementation to better follow the original algorithm in [`mlsmote_updated.py`](MLSMOTE/mlsmote_updated.py). This generated 282 synthetic observations and reduced the mean imbalance ratio from 12.68 to 8.38. 

### Performance
| Method  | Macro F1 | Micro F1
| ------------- |:-------------:|:--------------|
| Baseline      | 0.2601    | 0.5210
| MLSMOTE      | 0.2576  | 0.5197
| Gaussian MLSMOTE      | 0.2574    | 0.5193


However, our predictive performance actually decreased slightly. Even though we improved the representation of minority labels in the training data, the model didn't become better at predicting those labels. This suggests that reducing label imbalance alone wasn't sufficient to improve classification performance in our dataset. 

### Setback: Improved experimental design

After our MLSMOTE experiment, we returned to our original comparison between SMOTE and Global Gaussian Oversampling and realized that our original experimental design had some limitations. We were fully balancing the minority classes, which meant generating potentially excessive numbers of synthetic observations. Additionally, we were not using a separate validation set to tune our model parameters. 

In the revised experiment, we introduced 60/20/20 training, validation, and test sets using iterative multi-label stratification to better preserve genre frequencies across partitions. We also limited oversampling, tuned prediction thresholds using validation performance, and repeated the experiment with three different random seeds. Weighted logistic regression was added as a baseline to determine whether synthetic methods truly offered an advantage over class weighting. Additionally, hyperparameters and classification thresholds were optimized as shown below. This gave us a much more rigorous comparison of SMOTE and GGOS. The complete reproducible comparison is in [`experiment.ipynb`](final_GGOS/experiment.ipynb).

| Hyperparameter | Candidate values | Applicable methods |
|---|---|---|
| SVD components | 50, 100, 150 | All |
| Classification threshold | 0.1–0.9, increments of 0.1 | All |
| Target positive-to-negative ratio | 0.25, 0.50, 0.75, 1.00 | SMOTE, GGOS |
| Gaussian dispersion (α) | 0.25, 0.50, 0.75, 1.00, 1.25, 1.50 | GGOS |

## Final outcomes

| Method | Macro F1 Mean | Macro F1 SD | Micro F1 Mean | Micro F1 SD |
|---|---:|---:|---:|---:|
| Logistic regression | 0.300152 | 0.001238 | 0.430963 | 0.001155 |
| Weighted logistic regression | 0.370687 | 0.003820 | 0.465533 | 0.003348 |
| SMOTE | 0.392557 | 0.007033 | 0.525868 | 0.004051 |
| Global Gaussian Oversampling | 0.385380 | 0.010357 | 0.520307 | 0.018157 |

GGOS improved mean macro F1 by 28.40% and mean micro F1 by 20.73% relative to our baseline of unweighted logistic regression. Although SMOTE achieved the highest mean test macro F1 and micro F1, Global Gaussian Oversampling achieved comparable observed performance and outperformed both logistic regression baselines.

The comparison is visualized in [`results.png`](data_and_cleaning/results.png).

## What we learned and would do next

### What we learned

Perhaps the largest takeaway for our group was that text classification is, while somewhat time-consuming, simple for humans and difficult to replicate with classical machine learning models. Multi-label data offers an extra facet of complexity. However, oversampling and class weighting are effective methods for increasing classification metrics. 

Another lesson learned was the importance of good experimental design. Relying on one train/test split leaves ambiguity as to the reproducibility and effectiveness of a method. Designing a good experiment allows for more robust and communicable results. 

### Next steps

Future work on this project could go in many directions. SMOTE combined with Gaussian perturbation of points was one considered direction, and was even tested and found to outperform SMOTE on this dataset. However, the project requires a defensibly new method, and there are already published works on Gaussian perturbation-based SMOTE. 

Other possibilities that combine score optimization with computational resource management are incorporating undersampling as well as oversampling and testing the time spent on synthetic data creation between SMOTE and GGOS. 

Perhaps the most important next step would be to test GGOS versus SMOTE on different datasets and exploring non-text applications. 

Finally, one point of feedback brought up during project presentation was that the normal distribution may not be the best distribution for this application, and a Student’s t-distribution or other more variable distribution might offer better results. 

## Reproduction, contributions, and sources

### Reproduction

To reproduce the final results of this endeavor, follow the reproduction instructions in [README.md](README.md). 

### Contributions

All teammates contributed equally. Sujin provided the initial classification setup as well as the GGOS framework, preliminary experiment, and final comparison. Alyssa helped verify the functions, specifically with MLSMOTE comparisons, and helped synthesize and organize findings. Brayden helped brainstorm the project direction, built reproducible Gaussian MLSMOTE, and helped created visuals. 

### AI assistance

OpenAI’s ChatGPT (GPT-6) was used throughout the project to assist with coding, brainstorming, understanding new concepts, data visualization, and finding sources. In regards to this report, OpenAI’s ChatGPT (GPT-6) was used to consolidate references. 

### References

#### Data

Battos. (n.d.). MyAnimeList anime data [Data set]. Kaggle. https://www.kaggle.com/datasets/battos/myanimelist-animes
#### Papers and Articles

Charte, F., Rivera, A. J., del Jesus, M. J., & Herrera, F. (2015). MLSMOTE: Approaching imbalanced multilabel learning through synthetic instance generation. Knowledge-Based Systems, 89, 385–397. https://doi.org/10.1016/j.knosys.2015.07.019

Lee, H., Kim, J., & Kim, S. (2017). Gaussian-based SMOTE algorithm for solving skewed class distributions. International Journal of Fuzzy Logic and Intelligent Systems, 17(4), 229–234. https://doi.org/10.5391/IJFIS.2017.17.4.229

Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). SMOTE: Synthetic minority over-sampling technique. Journal of Artificial Intelligence Research, 16, 321–357. https://doi.org/10.1613/jair.953

Niteshsukhwani. (2020, June 15). Handling data imbalance in multi-label classification (MLSMOTE). TheCyPhy. https://medium.com/thecyphy/handling-data-imbalance-in-multi-label-classification-mlsmote-531155416b87 

#### Code

Niteshsukhwani. (n.d.). MLSMOTE [Computer software]. GitHub. https://github.com/niteshsukhwani/MLSMOTE 

#### Packages 
All experiments were conducted in Python. Data manipulation and numerical computations were performed using pandas (McKinney, 2010) and NumPy (Harris et al., 2020). Feature extraction, dimensionality reduction, classification, and performance evaluation were implemented using scikit-learn (Pedregosa et al., 2011). SMOTE was implemented using imbalanced-learn (Lemaître et al., 2017), and multi-label stratification was performed using the iterative-stratification package, based on the methodology of Sechidis et al. (2011). Data visualizations were produced using Matplotlib (Hunter, 2007). Package versions and environment specifications are documented in the repository's [pyproject.toml](pyproject.toml) and [uv.lock](uv.lock) files. 

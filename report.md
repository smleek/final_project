# Global Gaussian Oversampling: An Attempt at Improvement on SMOTE for Multi-Label Text Classification

Authors: Sujin Leek, Brayden Humpherys, Alyssa Wilson

## Introduction 

A common problem in machine learning classification is that there are more observations available for one class than another. This leads to stronger classification of one class and misleading metrics. To mitigate this issue, there are myriad oversampling techniques that seek to improve minority class performance. 

SMOTE (Synthetic Minority Over-sampling Technique) is one oversampling method often used for these situations, and common in text classification scenarios. 

## Dataset

The data we worked with for this project was a comprehensive anime genre classification dataset gathered from MyAnimeList and obtained via Kaggle. Original data includes title, synopsis, broadcast details, genres, production studios, user scores, and engagement metrics. 

Our goal was to use title and synopsis to predict genres. Each anime was assigned at least one genre, and usually more. An example observation is as follows: 

Title: Cowboy Bebop

Synopsis: Crime is timeless. By the year 2071, humanity has expanded across the galaxy, filling the surface of other planets with settlements like those on Earth. These new societies are plagued by murder, drug use, and theft, and intergalactic outlaws are hunted by a growing number of tough bounty hunters.  Spike Spiegel and Jet Black pursue criminals throughout space to make a humble living. Beneath his goofy and aloof demeanor, Spike is haunted by the weight of his violent past. Meanwhile, Jet manages his own troubled memories while taking care of Spike and the Bebop, their ship. The duo is joined by the beautiful con artist Faye Valentine, odd child Edward Wong Hau Pepelu Tivrusky IV, and Ein, a bioengineered Welsh corgi. While developing bonds and working to catch a colorful cast of criminals, the Bebop crew's lives are disrupted by a menace from Spike's past. As a rival's maniacal plot continues to unravel, Spike must choose between life with his newfound family or revenge for his old wounds.

Genres: Action, Sci-Fi

With strong data imbalance, it was clear that oversampling would be an important part of a good classifier for this dataset. 


## Motivation and Project Path

our motivation: use oversampling to improve text classification 

### Initial Results - SMOTE vs Global Gaussian Oversampling

### Setback - MLSMOTE 

### Setback - Improved Experimental Design 

## Conclusions and Final Results

## References 

Charte, F., Rivera, A. J., del Jesus, M. J., & Herrera, F. (2015). MLSMOTE: Approaching imbalanced multilabel learning through synthetic instance generation. Knowledge-Based Systems, 89, 385–397. https://doi.org/10.1016/j.knosys.2015.07.019

Lee, H., Kim, J., & Kim, S. (2017). Gaussian-based SMOTE algorithm for solving skewed class distributions. International Journal of Fuzzy Logic and Intelligent Systems, 17(4), 229–234. https://doi.org/10.5391/IJFIS.2017.17.4.229

Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). SMOTE: Synthetic minority over-sampling technique. Journal of Artificial Intelligence Research, 16, 321–357. https://doi.org/10.1613/jair.953
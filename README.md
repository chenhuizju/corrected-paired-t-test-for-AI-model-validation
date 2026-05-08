For object detection, image segmentation, image registration, and image classification tasks based on deep learning, conventional machine learning, and foundation models, 
statistical significance analysis is essential when performing five-fold cross-validation, ten-fold cross-validation, or external dataset evaluation. 
We provide ready-to-use Python implementations for paired t-tests and corrected paired t-tests.

Statistical significance of performance differences between different methods was evaluated using a corrected paired t-test 
to account for the dependence introduced by overlapping training data across folds (Nadeau & Bengio, 2003), using a two-tailed α = 0.05 significance criterion. 

This t-test is commonly adopted for comparing two methods under matched experimental conditions and has been widely used in machine learning and medical imaging studies

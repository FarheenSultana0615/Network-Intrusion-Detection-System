# Summary (means over seeds; ANN = 3 seeds, SVM = 1 deterministic run)

| Model | Strategy | Train acc | Test acc | Train macro-F1 | Test macro-F1 |
|---|---|---|---|---|---|
| SVM | none | 0.985 | 0.748 | 0.825 | 0.516 |
| SVM | class_weight | 0.951 | 0.765 | 0.671 | 0.600 |
| SVM | oversample | 0.979 | 0.760 | 0.759 | 0.604 |
| SVM | smote | 0.978 | 0.759 | 0.757 | 0.601 |
| ANN | none | 0.995 | 0.766 | 0.894 | 0.542 (sd 0.010) |
| ANN | class_weight | 0.982 | 0.771 | 0.762 | 0.591 (sd 0.016) |
| ANN | oversample | 0.993 | 0.772 | 0.846 | 0.583 (sd 0.017) |
| ANN | smote | 0.993 | 0.767 | 0.845 | 0.595 (sd 0.009) |

## Precision per class (test)
| Model | Strategy | normal | DoS | Probe | R2L | U2R |
|---|---|---|---|---|---|---|
| SVM | none | 0.657 | 0.899 | 0.837 | 0.990 | 0.500 |
| SVM | class_weight | 0.702 | 0.900 | 0.800 | 0.735 | 0.144 |
| SVM | oversample | 0.675 | 0.899 | 0.837 | 0.946 | 0.224 |
| SVM | smote | 0.675 | 0.899 | 0.837 | 0.945 | 0.213 |
| ANN | none | 0.684 | 0.944 | 0.792 | 0.696 | 0.519 |
| ANN | class_weight | 0.705 | 0.957 | 0.690 | 0.663 | 0.245 |
| ANN | oversample | 0.692 | 0.952 | 0.745 | 0.818 | 0.228 |
| ANN | smote | 0.679 | 0.923 | 0.809 | 0.956 | 0.307 |

## Recall per class (test)
| Model | Strategy | normal | DoS | Probe | R2L | U2R |
|---|---|---|---|---|---|---|
| SVM | none | 0.927 | 0.791 | 0.678 | 0.106 | 0.015 |
| SVM | class_weight | 0.907 | 0.790 | 0.733 | 0.259 | 0.463 |
| SVM | oversample | 0.919 | 0.791 | 0.678 | 0.218 | 0.448 |
| SVM | smote | 0.919 | 0.791 | 0.678 | 0.214 | 0.448 |
| ANN | none | 0.953 | 0.813 | 0.588 | 0.179 | 0.045 |
| ANN | class_weight | 0.929 | 0.837 | 0.591 | 0.227 | 0.433 |
| ANN | oversample | 0.946 | 0.808 | 0.682 | 0.185 | 0.229 |
| ANN | smote | 0.937 | 0.811 | 0.650 | 0.195 | 0.259 |

## F1 per class (test)
| Model | Strategy | normal | DoS | Probe | R2L | U2R |
|---|---|---|---|---|---|---|
| SVM | none | 0.769 | 0.842 | 0.749 | 0.192 | 0.029 |
| SVM | class_weight | 0.792 | 0.841 | 0.765 | 0.383 | 0.220 |
| SVM | oversample | 0.778 | 0.842 | 0.749 | 0.354 | 0.299 |
| SVM | smote | 0.778 | 0.842 | 0.749 | 0.349 | 0.288 |
| ANN | none | 0.796 | 0.873 | 0.674 | 0.283 | 0.081 |
| ANN | class_weight | 0.801 | 0.893 | 0.636 | 0.338 | 0.289 |
| ANN | oversample | 0.799 | 0.874 | 0.712 | 0.301 | 0.228 |
| ANN | smote | 0.788 | 0.863 | 0.720 | 0.323 | 0.280 |

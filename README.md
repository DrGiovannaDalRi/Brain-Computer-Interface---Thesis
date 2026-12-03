# Brain-Computer Interface and Neurorecovery – Thesis

## Author
Dr. Giovanna Dal Rì, Medical Doctor and Biomedical Engineer

## Motivation
This project was conducted for my thesis in Medicine and Biomedical Engineering (MedTec). I personally recorded the EEG data and programmed the entire BCI system.

## Pipeline
1. EEG Recording
2. EEG Filtering
3. Epoch Extraction
4. Blink Rejection
5. Large Laplacian Filtering
6. Matched Filtering
7. Feature Extraction
8. WGAN-GP Feature Augmentation
9. Random Forest Classification
10. SHAP Explainability

## Description
End-to-end BCI pipeline developed as an undergraduate thesis project in medicine and engineering, bridging EEG signal acquisition, signal processing, machine-learning decoding, and an interactive gaming application.

The EEG data were recorded at Aalborg University from two healthy participants. The scalp electrodes used were Fp1, F3, F4, C3, Cz, C4, P3 and P4. The events were right-wrist motor imagery, left-wrist motor imagery, and idle. No EMG or actual movements were recorded.

### Signal processing
Signal processing involves:
- Detrending: removes slow trends from the data, so that the underlying fluctuations can be analyzed without long-term drifts distorting the results
- Bandpass filtering: keeps the 8–30 Hz range, which includes the alpha (mu) and beta rhythms associated with motor activity
- Epoching: divides the continuous EEG signal into windows (epochs), each containing one event of interest
- Blink and artifact detection: uses the Fp1 electrode to detect blinks and other artifacts in the EEG signal
- Large Laplacian filtering: enhances local activity by subtracting the average of the surrounding electrodes from each channel
- Matched filtering: correlates the EEG signal with a predefined template designed to resemble the expected signal

### Feature extraction
The extracted features are temporal and spectral. Only the most influential features, according to their SHAP values, are kept.

The temporal features of interest are:
- Point of maximum negativity
- Mean amplitude
- Windowed mean amplitude
- Linear regression slope
- Linear regression intercept
- Variance
- Skewness
- Kurtosis

The spectral features of interest are:
- Power spectral density (PSD) for every 1 Hz bin in the 8–30 Hz range

### Feature augmentation
The features were augmented with a Wasserstein GAN with gradient penalty (WGAN-GP), which improved classification performance.

### Machine learning
Several machine-learning models were tested, and only the one with the highest accuracy, Random Forest, was kept.
A cascaded classifier framework was implemented: the first classifier distinguishes between motor imagery and idle, while the second distinguishes between right-wrist and left-wrist motor imagery.
The best combination of hyperparameters was found through grid search.

<div align="center">
<img width="400" height="450" alt="Cascaded Framework" src="https://github.com/user-attachments/assets/9b862fec-89c0-4cc2-962c-f553e26933f3" />
</div>

### Actuator
The actuator was an exergame platform. It gave a command (right wrist, left wrist, or idle) and compared it with the user's execution, as decoded by the BCI. If the execution was correct, the game proceeded.

<div align="center">
<img width="600" height="300" alt="Actuator" src="https://github.com/user-attachments/assets/bdf15c66-5507-4c60-a3ab-90fc97f142b2" />
</div>

### Validation
The BCI system was validated in real time by one of the two healthy participants whose EEG data were initially recorded. The validation used a task-reward system built into the actuator platform.

<div align="center">
<img width="600" height="400" alt="Validation Flowchart" src="https://github.com/user-attachments/assets/c9de0c09-3b1a-4076-a3eb-41f1b3efa887" />
</div>

### Performance
The performance of the WGAN-GP feature augmentation was evaluated with Pearson correlation coefficients and Kolmogorov–Smirnov (KS) test statistics.

The performance of the ML models was evaluated through 5-fold cross-validation.

### Results
Feature augmentation achieved the following Pearson correlation coefficients for each class:
- Idle (0.91)
- Right-wrist motor imagery (0.89)
- Left-wrist motor imagery (0.76)

The following KS test statistics were also obtained for each class:
- Idle (0.09)
- Right-wrist motor imagery (0.12)
- Left-wrist motor imagery (0.18)
  
The first ML classifier achieved the following performance:
- Accuracy: 0.933 ± 0.010
- Precision: 0.95 ± 0.01
- Recall: 0.95 ± 0.01
- F1 score: 0.95 ± 0.01

The confusion matrix of the first classifier is shown in the following image:
<div align="center">
<img width="500" height="350" alt="Confusion Matrix First Classifier" src="https://github.com/user-attachments/assets/f46f6e68-0e6c-4b35-b2c6-1ef55f9b5929" />
</div>

The SHAP analysis of the first classifier is shown in the following image:
<div align="center">
<img width="600" height="350" alt="SHAP explainability First Classifier" src="https://github.com/user-attachments/assets/9aaa40d6-d70c-462c-8133-92c44a283e38" />
</div>

The most influential EEG feature was variance.

The second ML classifier achieved the following performance:
- Accuracy: 0.965 ± 0.010
- Precision: 0.97 ± 0.01
- Recall: 0.96 ± 0.01
- F1 score: 0.97 ± 0.01

The confusion matrix of the second classifier is shown in the following image:
<div align="center">
<img width="500" height="350" alt="Confusion Matrix Second Classifier" src="https://github.com/user-attachments/assets/ad058e18-208c-4283-a358-87a448cc5346" />
</div>

The SHAP analysis of the second classifier is shown in the following image:
<div align="center">
<img width="600" height="350" alt="SHAP explainability Second Classifier" src="https://github.com/user-attachments/assets/698848cd-fb1f-4190-9f67-e86e0e506ae5" />
</div>

The most influential EEG feature was the PSD in the 29–30 Hz bin.

### Discussion
The presented BCI system has key characteristics that distinguish it from other systems. First, no physical movement is needed for the BCI to function. Second, the task-reward framework implemented in the actuator allowed validation and could potentially induce neuroplasticity and support neurorecovery.

### Conclusion
The system is not designed for a specific pathology: in principle, it could be used by any patient able to understand the requested movements or tasks.

## Tech Stack
* Language: Python 3.10+
* Libraries: see requirements.txt

## Materials
* The EEG data cannot be shared in this repository

## License
This project is licensed under the **Apache License 2.0** - see the [LICENSE](LICENSE) file for details.

Under this license, you are free to use, modify, and distribute the code for academic or commercial purposes, provided that original authorship is attributed and modified files retain notices of changes.

## Citation
If you use this code, the WGAN-GP feature augmentation pipeline, or the BCI framework in your research, please cite it as follows:

```bibtex
@mastersthesis{DalRi2025BCI,
  author       = {Dal Rì, Giovanna},
  title        = {End-to-End BCI Pipeline with WGAN-GP Feature Augmentation and Exergame Actuator for Neurorecovery},
  school       = {Medicine and Biomedical Engineering (MedTec), Humanitas University and Politecnico di Milano},
  year         = {2025},
  url          = {https://github.com/DrGiovannaDalRi/Brain-Computer-Interface---Thesis}
}
```

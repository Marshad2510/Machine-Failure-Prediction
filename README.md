# Machine Failure Prediction

## 1. Project Overview

This project uses machine learning to predict whether industrial machines will experience failures based on their operating conditions.



This project uses the AI4I2020 Predictive Maintenance Dataset and compares Logistic Regression and Random Forest classification models. It also investigates whether hyperparameter tuning can improve a models performance.

## 2. Dataset

**Dataset:** AI4I 2020 Predictive Maintenance Dataset

- **Source:** [Kaggle – Predictive Maintenance Dataset](https://www.kaggle.com/datasets/stephanmatzka/predictive-maintenance-dataset-ai4i-2020)
- **Records:** 10,000
- **Original features:** 14 columns
- **Task:** Binary classification
- **Target:** `Machine failure` (0 = No failure, 1 = Failure)
- **Licence:** [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)

The dataset contains machine operating measurements, including air temperature, process temperature, rotational speed, torque and tool wear, alongside machine types and failure informations.



The dataset is synthetic and was designed for predictive maintenance research.

## 3. Methodology

The dataset was explored and prepared before training and evaluating the machine learning models.



The main steps included:

- Exploring the data to understand its contents and identify any potential issues.
- Checking for missing values and duplicate records.
- Using one-hot encoding to convert machine types (H, L and M) into separate numerical columns so that the models can understand and use.
- Separating the input features from the target variable (Machine failure).
- Splitting the data into 80% training data and 20% testing data. Stratification maintained the proportion of failures in both sets, and random_state=42 ensured a reproducible split.
- Training and evaluating the models Logistic Regression and Random Forest, using class weighting to help address the imbalances between failure and non-failure records.
- Tuning the Random Forest using GridSearchCV to test different model settings. Five-fold cross-validation compared the settings by training and validating across five different splits of the training data, using recall to select the best configuration.
- Comparing model performances using accuracy, precision, recall and F1-score.

## 4. Models and Results

Three model configurations were evaluated on the test dataset.

| **Model**           | **Accuracy** | **Precision** | **Recall** | **F1-score** |
| ------------------- | ------------ | ------------- | ---------- | ------------ |
| Logistic Regression | 82.50%       | 14.21%        | 82.35%     | 24.24%       |
| Random Forest       | 97.90%       | 96.43%        | 39.71%     | 56.25%       |
| Tuned Random Forest | 97.70%       | 66.18%        | 66.18%     | 66.18%       |

The original Random Forest achieved the highest accuracy and precision results, while Logistic Regression achieved the highest recall result. Hyperparameter tuning improved the Random Forest's recall and F1-scores, resulting in a more balanced performance.

## 5. Repository Contents

| **File**                    | **Description**                                                                                             |
| --------------------------- | ----------------------------------------------------------------------------------------------------------- |
| `Predict_Maintenance.ipynb` | Jupyter Notebook containing data exploration, preprocessing, model training, evaluation and visualisations. |
| `Predict_Maintenance.py`    | Python script containing the machine learning implementation.                                               |

## 6. How to Run

### Jupyter Notebook

1. Visit the [AI4I 2020 dataset on Kaggle](https://www.kaggle.com/datasets/stephanmatzka/predictive-maintenance-dataset-ai4i-2020).
2. Click **Download**, then select **Download dataset as ZIP**.
3. Keep the file zipped and rename it to `archive.zip` if necessary.
4. Ensure the ZIP file contains `ai4i2020.csv`.
5. Open [Google Colab](https://colab.research.google.com/) and select **New Notebook**.
6. In the new notebook, select **File → Open notebook → GitHub**.
7. Enter the repository URL: `https://github.com/Marshad2510/Machine-Failure-Prediction`
8. Select `Predict_Maintenance.ipynb` and open it.
9. Open the **Files** panel on the left-hand side of Colab and upload `archive.zip`.
10. Run the notebook cells in order, from beginning to end.

The notebook will extract and load the dataset automatically.

### Python Script

1. Open Predict_Maintenance.py from the GitHub repository and download it.
2. Open Google Colab and create a New Notebook.
3. Upload both Predict_Maintenance.py and archive.zip using the Files panel.
4. Enter the following command in a code cell:
   ```python
   %run /content/Predict_Maintenance.py
   ```
5. Run the cell to execute the Python script.

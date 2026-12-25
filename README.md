# Diabetes Prediction with a Neural Network

A small TensorFlow/Keras neural network that predicts whether a patient has diabetes from eight health measurements.

> This is a learning project. It is not medical advice and must not be used to diagnose anyone.

## Result

| | Score |
|---|---|
| **Test accuracy** | **77.9%** |
| Test loss | 0.475 |

About two thirds of the patients in this dataset do not have diabetes, so always answering "no" would already score roughly 65%.

## Data

The Pima Indians Diabetes dataset (`diabetes.csv`), with columns such as pregnancies, glucose, blood pressure, skin thickness, insulin and BMI. The last column, `Outcome`, is the label.

- Features are standardized with `StandardScaler`.
- Split: 60% training, 20% validation, 20% test.

## Model

```
8 inputs → Dense 16 (ReLU) → Dense 16 (ReLU) → Dense 1 (sigmoid)
```

Trained for 20 epochs with Adam (learning rate 0.001) and binary cross-entropy loss.

## Limitations and next steps

- **Class balancing was prepared but not used.** The notebook creates a balanced dataset with `RandomOverSampler`, but the model is trained on the original data.
- **Only accuracy was measured.** For a health problem, recall matters more, because it shows how many real cases were missed.
- **The scaler saw all the data** before the split. It should be fitted on the training part only.
- Next: balance only the training data, report recall, precision and F1, and compare with logistic regression.

## Run it

1. Download the Pima Indians Diabetes dataset, for example from Kaggle, and name it `diabetes.csv`.
2. Open `diabetes_prediction_nn.ipynb` in Google Colab and upload the file.
3. Run the first cell. On recent versions of Keras, change `metrics="accuracy"` to `metrics=["accuracy"]`.

**Built with:** Python, TensorFlow/Keras, scikit-learn, imbalanced-learn, pandas

# Predictive Modeling Using Machine Learning

This project trains supervised machine learning models on the `Indian_Kids_Screen_Time.csv` dataset to predict whether a child exceeded the recommended daily screen-time limit.

## Features

- Cleans and prepares the dataset with numeric scaling and categorical one-hot encoding.
- Trains two classification models:
  - Decision Tree
  - Random Forest
- Evaluates models using accuracy, precision, recall, F1 score, ROC-AUC, and classification reports.
- Generates performance visualizations:
  - Confusion matrices
  - ROC curve comparison
  - Random Forest feature importance chart
- Saves trained models as `.joblib` files.

## Project Structure

```text
.
├── Indian_Kids_Screen_Time.csv
├── README.md
├── requirements.txt
├── src/
│   └── train_model.py
├── outputs/        # generated after training
└── models/         # generated after training
```

## How to Run

1. Create a virtual environment:

```bash
python -m venv .venv
```

2. Activate it:

```bash
.venv\Scripts\activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Train and evaluate the models:

```bash
python src/train_model.py
```

The generated metrics and charts will be saved in the `outputs/` folder. Trained models will be saved in the `models/` folder.

## Dataset

The target variable is:

```text
Exceeded_Recommended_Limit
```

The model uses the remaining columns as input features, including age, gender, average daily screen time, primary device, educational-to-recreational ratio, health impacts, and location type.

## Upload to GitHub

Run these commands from the project folder:

```bash
git init
git add .
git commit -m "Add predictive modeling project"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
git push -u origin main
```

Replace `YOUR-USERNAME` and `YOUR-REPOSITORY` with your GitHub details.

# 🏠 House Price Prediction

This project focuses on building a machine learning model to predict house prices based on different features in the dataset. The goal is to understand the data, try multiple models, and find which one performs best.

## 📌 What the code does

First, the required libraries like NumPy, Pandas, Matplotlib, and Scikit-learn are imported. These help with data handling, visualization, and building machine learning models.

- The dataset is then loaded and explored. This step includes checking for missing values, understanding the data types, and getting a general idea of how the features are distributed.

After that, the data is cleaned and prepared. Missing values are handled, categorical variables are encoded, and numerical features are scaled. A preprocessing pipeline is used so that all these steps are applied consistently.

The dataset is then split into training and testing sets. The training data is used to train the models, while the test data is used to evaluate their performance.

Multiple regression models are tried, including Linear Regression, Ridge, Lasso, Random Forest, and Histogram Gradient Boosting. This helps in comparing different approaches instead of relying on just one model.

To get reliable results, K-Fold cross-validation is used. This means the model is trained and tested multiple times on different splits of the data, which gives a better estimate of its performance.

The models are evaluated using metrics like RMSE, MAE, and R² score. These metrics help in understanding how accurate the predictions are.

A pipeline is used to combine preprocessing and modeling into a single workflow. This makes the code cleaner and avoids data leakage.

## 🚀 Running the Streamlit App

You can interact with the best performing model directly in your browser!

### Installation
```bash
pip install -r requirements.txt
```

### Running the App
```bash
streamlit run app.py
```

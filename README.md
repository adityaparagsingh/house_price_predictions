# California Housing Data Preprocessing

This project focuses on preprocessing the California Housing dataset using Python and Scikit-learn. I am following the dataset and concepts introduced in the second chapter of *Hands-On Machine Learning with Scikit-Learn and TensorFlow* by Aurélien Géron.

The main objective is to understand how to prepare raw data for Machine Learning by handling missing values, scaling numerical features, encoding categorical features, and creating preprocessing pipelines.

## About the Dataset

### Context

The dataset is based on information collected during the 1990 California census. It contains housing-related information about different districts in California, along with some statistical details about their population, income, and housing conditions.

This dataset is commonly used as an introductory example for learning Machine Learning because it has a manageable size and requires some basic data cleaning and preprocessing before it can be used for training models.

Since the data comes from the 1990 census, it may not represent current housing prices, but it is useful for understanding the fundamentals of data preprocessing and Machine Learning.

### Dataset Features

The dataset contains the following columns:

| Feature | Description |
|---|---|
| longitude | Longitude of the district |
| latitude | Latitude of the district |
| housing_median_age | Median age of houses in the district |
| total_rooms | Total number of rooms |
| total_bedrooms | Total number of bedrooms |
| population | Total population of the district |
| households | Total number of households |
| median_income | Median income of households |
| median_house_value | Median house value (target variable) |
| ocean_proximity | Categorical feature representing proximity to the ocean |

## Libraries Used

- Python
- Pandas
- NumPy
- Scikit-learn

## What I Did

### 1. Loading the Dataset

Loaded the `housing.csv` dataset using Pandas.

### 2. Stratified Train-Test Split

Created an `income_cat` column using `median_income` and divided the income values into five categories using `pd.cut()`.

Used `StratifiedShuffleSplit` to split the dataset into:
- 80% Training data
- 20% Testing data

This helps maintain a similar distribution of income categories in both datasets.

### 3. Separating Features and Labels

Separated the target column `median_house_value` from the remaining features.

- Features: All columns except `median_house_value`.
- Labels: `median_house_value`.

### 4. Separating Numerical and Categorical Columns

Separated the columns into two groups:

- Numerical attributes: All columns except `ocean_proximity`.
- Categorical attributes: `ocean_proximity`.

### 5. Numerical Pipeline

Created a pipeline for numerical columns using:

- `SimpleImputer(strategy='median')` to replace missing values with the median.
- `StandardScaler()` to standardize numerical features.

### 6. Categorical Pipeline

Created another pipeline using `OneHotEncoder(handle_unknown='ignore')` to convert categorical values into numerical format.

### 7. ColumnTransformer

Used `ColumnTransformer` to combine both pipelines and apply the appropriate preprocessing steps to numerical and categorical columns.

### 8. Final Transformation

Applied the complete pipeline to the training dataset using:

```python
housing_prepared = full_pipeline.fit_transform(housing)
```

The final output contains the preprocessed features, which can now be used for training a Machine Learning model.

## Project Structure

```text
California-Housing/
│
├── housing.csv
├── main.py
└── README.md
```

## How to Run

Install the required libraries:

```bash
pip install pandas numpy scikit-learn
```

Run the Python file:

```bash
python main.py
```

## What I Learned

- Understanding and exploring a real-world dataset.
- Stratified sampling and train-test splitting.
- Handling missing values using SimpleImputer.
- Feature scaling using StandardScaler.
- Categorical feature encoding using OneHotEncoder.
- Creating pipelines using Scikit-learn.
- Combining multiple preprocessing steps using ColumnTransformer.

## What's Next?

The next step is to train different Machine Learning models on the prepared dataset and compare their performance using appropriate evaluation metrics.

---

Part of my Data Science and Machine Learning practice.

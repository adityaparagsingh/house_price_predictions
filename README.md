# California Housing Data Preprocessing

This project focuses on preprocessing the California Housing dataset using Python and Scikit-learn. I worked on preparing the dataset for Machine Learning by handling missing values, scaling numerical features, encoding categorical features, and creating preprocessing pipelines.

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

- Stratified sampling and train-test splitting.
- Handling missing values using SimpleImputer.
- Feature scaling using StandardScaler.
- Categorical feature encoding using OneHotEncoder.
- Creating pipelines using Scikit-learn.
- Combining multiple preprocessing steps using ColumnTransformer.

## What's Next?

The next step is to train Machine Learning models on the prepared dataset and compare their performance using different evaluation metrics.

---

**Part of my Data Science and Machine Learning practice.**

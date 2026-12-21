# California Housing Price Prediction

This project is based on the California Housing dataset used in the second chapter of *Hands-On Machine Learning with Scikit-Learn and TensorFlow* by Aurélien Géron.

The project started with exploring and cleaning the dataset and gradually moved towards building a Machine Learning model to predict median house values in different California districts.

I have worked on data analysis, preprocessing, creating pipelines, training a Random Forest Regression model, and making predictions on new data.

## About the Dataset

### Context

The dataset contains information collected from the 1990 California census. It includes housing-related details about different districts in California, along with information about their population, income, and housing conditions.

This dataset is useful for learning Machine Learning because it has a manageable size and requires some data cleaning and preprocessing before it can be used for model training.

Since the data is from 1990, it may not represent current housing prices, but it provides a good starting point for understanding regression and Machine Learning concepts.

### Dataset Features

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
| ocean_proximity | Proximity of the district to the ocean |

## Libraries Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib

## Project Structure

```text
California-Housing/
│
├── README.md
│
├── analysing_cleaning_data1.ipynb
├── analysing_cleaning_data2.ipynb
│
├── housing.csv
│
├── input.csv
├── input - Copy.csv
├── output.csv
│
├── main.py
├── main_old.py
│
├── pipeline.pkl
└── model.pkl (generated after training)
```

## Project Workflow

### 1. Data Analysis and Cleaning

Used Jupyter Notebooks to explore the dataset and understand its different features.

Worked on analysing the data, identifying missing values, understanding feature distributions, and performing the required cleaning steps.

### 2. Stratified Train-Test Split

Created an `income_cat` column using `median_income` and divided the income values into five categories using `pd.cut()`.

Used `StratifiedShuffleSplit` to divide the dataset into:

- 80% Training data
- 20% Testing data

This helps maintain a similar distribution of income categories in both datasets.

### 3. Separating Features and Labels

Separated the target column `median_house_value` from the remaining features.

- Features: All columns except `median_house_value`.
- Labels: `median_house_value`.

### 4. Data Preprocessing

Separated the numerical and categorical columns.

Created two separate preprocessing pipelines.

**Numerical Pipeline**

- `SimpleImputer(strategy='median')` to replace missing values with the median.
- `StandardScaler()` to standardize numerical features.

**Categorical Pipeline**

- `OneHotEncoder(handle_unknown='ignore')` to convert categorical values into numerical representations.

Used `ColumnTransformer` to combine both pipelines and apply the appropriate transformations to their respective columns.

### 5. Model Training

After preprocessing the training data, trained a Random Forest Regression model using Scikit-learn.

```python
model = RandomForestRegressor(random_state=42)
model.fit(housing_prepared, housing_labels)
```

The model learns patterns from the housing features and uses them to predict `median_house_value`.

### 6. Saving the Model and Pipeline

Used Joblib to save both the trained model and the preprocessing pipeline.

```python
joblib.dump(model, MODEL_FILE)
joblib.dump(pipeline, PIPELINE_FILE)
```

Two files are generated:

- `model.pkl` stores the trained Random Forest model.
- `pipeline.pkl` stores the preprocessing pipeline.

Saving these files allows me to reuse the trained model without training it again every time.

### 7. Making Predictions on New Data

Once the model is trained and saved, the code enters the inference phase when `model.pkl` already exists.

It performs the following operations:

1. Loads the saved model and preprocessing pipeline.
2. Reads new housing data from `input.csv`.
3. Applies the saved preprocessing pipeline using `transform()`.
4. Predicts house values using the trained model.
5. Adds the predictions to the input dataset.
6. Saves the final results in `output.csv`.

The predictions are stored in a new `median_house_value` column.

## Complete Workflow

```mermaid
flowchart TD
    A["California Housing Dataset"]
    B["Data Analysis and Cleaning"]
    C["Stratified Train-Test Split"]
    D["Separate Features and Labels"]
    E["Numerical and Categorical Pipelines"]
    F["ColumnTransformer"]
    G["Preprocessed Training Data"]
    H["Random Forest Regressor"]
    I["Train Model"]
    J["Save Model and Pipeline"]
    K["Load New Input Data"]
    L["Load Saved Model and Pipeline"]
    M["Transform Input Data"]
    N["Predict House Values"]
    O["Save Predictions to output.csv"]

    A --> B --> C --> D --> E --> F --> G
    G --> H --> I --> J
    J --> L
    K --> M
    L --> M
    M --> N --> O
```

## How to Run

### 1. Install the Required Libraries

```bash
pip install pandas numpy scikit-learn joblib
```

### 2. Run the Python File

```bash
python main.py
```

### 3. Training Phase

If `model.pkl` does not exist, the program:

- Loads `housing.csv`.
- Preprocesses the training data.
- Trains the Random Forest Regression model.
- Saves the model and preprocessing pipeline.

### 4. Inference Phase

If `model.pkl` already exists, the program:

- Loads the saved model and pipeline.
- Reads the data from `input.csv`.
- Generates predictions.
- Saves the results in `output.csv`.

For inference, `input.csv` should contain the required feature columns, excluding `median_house_value`.

To train the model again, remove the existing `model.pkl` and run `main.py`.

## What I Learned

- Exploring and analysing a real-world dataset using Pandas.
- Handling missing values and preprocessing numerical data.
- Using stratified sampling for train-test splitting.
- Applying StandardScaler and OneHotEncoder.
- Creating reusable pipelines using Scikit-learn.
- Using ColumnTransformer for different types of features.
- Training a Random Forest Regression model.
- Saving and loading trained models using Joblib.
- Making predictions on new datasets using a saved model and pipeline.

## Future Improvements

- Experiment with other regression algorithms.
- Evaluate the model using MAE, RMSE and R² score.
- Perform cross-validation.
- Tune Random Forest hyperparameters.
- Improve prediction accuracy.

---


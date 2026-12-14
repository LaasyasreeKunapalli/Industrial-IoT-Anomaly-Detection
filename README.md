
# Industrial IoT Anomaly Detection

## Project Overview
This project uses machine learning to identify potential machine failures based on industrial sensor readings.

## Objectives
- Analyse industrial machine sensor data.
- Preprocess the dataset.
- Train a Random Forest classification model.
- Predict potential machine failures.
- Display predictions through a Streamlit dashboard.

## Dataset
UCI AI4I 2020 Predictive Maintenance Dataset.

Dataset source:
https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset

The dataset is synthetic and represents industrial predictive-maintenance conditions.

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Streamlit

## Machine Learning Model
Random Forest Classifier.

## How to Run
1. Install the required libraries:
   pip install -r requirements.txt

2. Start the application:
   streamlit run app.py

3. Enter machine sensor readings and click Predict Machine Condition.

## Project Limitations
The model currently has limited recall for machine failures. It is an academic demonstration and is not validated for real industrial deployment.

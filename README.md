# AI-Based Insider Threat Detection System

An AI/ML-based cybersecurity project designed to identify potentially suspicious user activities and support insider threat detection through behavioral analysis and machine learning.

## Project Overview

This project analyzes user activity patterns to identify unusual behavior that may indicate potential insider threats. It combines behavioral feature engineering, anomaly detection, deep learning, and model explainability to support security monitoring.

## Technologies Used

- **Python** – Core programming language
- **Pandas & NumPy** – Data processing and numerical operations
- **Scikit-learn** – Machine learning and anomaly detection
- **PyTorch** – Deep learning and LSTM models
- **SHAP** – Model explainability
- **Streamlit** – Interactive dashboard
- **SQLite** – Data storage
- **Matplotlib & Seaborn** – Data visualization

## Main Components

- Data preprocessing and feature engineering
- User behavioral analysis
- Anomaly detection using Isolation Forest
- LSTM-based sequence analysis
- Ensemble-based threat scoring
- Model explainability
- Interactive dashboard
- Email alert functionality

## Project Structure

```text
insider-threat-detection/
├── notebooks/
├── research/
├── src/
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

1. Clone the repository:

   `git clone YOUR_REPOSITORY_URL`

2. Open the project folder:

   `cd insider-threat-detection`

3. Create a virtual environment:

   `python -m venv venv`

4. Activate it on Windows:

   `venv\Scripts\activate`

5. Install dependencies:

   `pip install -r requirements.txt`
   ##Email Activity Analysis

The system analyses email activity logs to understand users' communication patterns and identify potentially unusual activity.

The email feature extraction module processes large email datasets in chunks of 100,000 records using Pandas.

**Features extracted:**
- Total number of emails per user
- Number of unique email activity days
- After-hours email activity (before 8 AM and from 6 PM onwards)
- Weekend email activity

The extracted features are grouped by user and saved as `data/email_features.csv` for further behavioural analysis and machine learning.

**Implementation:** `src/email_features.py`  ### Device Activity Analysis

The system analyses device activity logs to understand users' device usage patterns and identify potentially unusual behaviour.

The device feature extraction module processes large datasets in chunks of 100,000 records using Pandas.

**Features extracted:**
- Total device events per user
- Number of unique device actions
- After-hours device activity (before 8 AM and from 6 PM onwards)
- Weekend device activity
- Number of unique device activity days

The extracted features are grouped by user and saved as `data/device_features.csv` for further behavioural analysis and machine learning.

**Implementation:** `src/device_features.py`

### HTTP Activity Analysis

The system analyses users' HTTP activity logs to extract behavioural features that help identify potentially unusual web activity.

The HTTP feature extraction module processes large datasets in chunks of 100,000 records using Pandas.

**Features extracted:**
- Total HTTP events per user
- Number of unique URLs
- After-hours HTTP activity (before 8 AM and from 6 PM onwards)
- Weekend HTTP activity
- Number of unique activity days, aggregated across chunks

The extracted features are saved as `data/http_features.csv` for further behavioural analysis and machine learning.

**Implementation:** `src/http_features.py`

## Configuration

Create a `.env` file in the project root and configure the environment variables required by the application.

Do not upload `.env` or any actual credentials to GitHub.

## Running the Project

The dashboard can be started using:

`streamlit run src/dashboard.py`

Check the project configuration before running other components.

## Dataset

Dataset files and generated outputs are excluded from this repository. Use the appropriate authorized dataset and configure the required file paths before running the project.

## Future Improvements

- Improve detection accuracy
- Add additional behavioral indicators
- Enhance dashboard visualizations
- Improve alert management
- Add further model evaluation and explainability features

## Author

BTech Computer Science and Engineering (AI & ML) Student
# AI-Based Insider Threat Detection System

An AI/ML-based cybersecurity project designed to identify potentially suspicious user activities and support insider threat detection through behavioural analysis and machine learning.

## Project Overview

This project analyses user activity patterns to identify unusual behaviour that may indicate potential insider threats. It combines behavioural feature engineering, anomaly detection, deep learning, ensemble scoring and model explainability to support security monitoring.

## Technologies Used

- **Python** – Core programming language
- **Pandas & NumPy** – Data processing and numerical operations
- **Scikit-learn** – Machine learning and anomaly detection
- **PyTorch** – Deep learning and LSTM models
- **SHAP** – Model explainability
- **Streamlit** – Interactive dashboard
- **SQLite** – Data storage
- **Matplotlib & Seaborn** – Data visualization

## Main Components

- Data preprocessing and feature engineering
- User behavioural analysis
- HTTP, email, file and device activity analysis
- Anomaly detection using Isolation Forest
- LSTM-based sequence analysis
- Ensemble-based threat scoring
- Model explainability
- Interactive dashboard
- Email alert functionality

## Activity Feature Extraction

The system extracts behavioural features from different user activity logs.

### Email Activity Analysis

Analyses users' email communication patterns.

**Features extracted:**
- Total emails per user
- Unique email activity days
- After-hours email activity (before 8 AM and from 6 PM onwards)
- Weekend email activity

**Output:** `data/email_features.csv`

**Implementation:** `src/email_features.py`

### Device Activity Analysis

Analyses users' device usage patterns.

**Features extracted:**
- Total device events per user
- Unique device actions
- After-hours device activity
- Weekend device activity
- Unique device activity days

**Output:** `data/device_features.csv`

**Implementation:** `src/device_features.py`

### HTTP Activity Analysis

Analyses users' web activity to identify potentially unusual browsing behaviour.

**Features extracted:**
- Total HTTP events per user
- Chunk-aggregated distinct URL counts
- After-hours HTTP activity
- Weekend HTTP activity
- Chunk-aggregated distinct activity-day counts

**Output:** `data/http_features.csv`

**Implementation:** `src/http_features.py`

### File Activity Analysis

Analyses users' file access and usage patterns.

**Features extracted:**
- Total file events per user
- Unique filenames accessed
- After-hours file activity
- Weekend file activity
- Unique file activity days

**Output:** `data/file_features.csv`

**Implementation:** `src/file_features.py`

## Feature Integration

The system combines the extracted features into one master dataset.

- Integrates logon, file, email, HTTP, device and psychometric features.
- Uses the common user identifier to merge datasets.
- Fills missing numeric values with zero.
- Creates a consolidated master feature dataset.

**Output:** `data/master_features.csv`

**Implementation:** `src/combine_features.py`

## Project Structure

```text
insider-threat-detection/
├── notebooks/          # Jupyter notebooks
├── research/           # Research and project documentation
├── src/                # Python source code
├── requirements.txt    # Python dependencies
├── README.md           # Project documentation
└── .gitignore          # Files excluded from Git
```

## Installation

1. Clone the repository:

   `git clone YOUR_REPOSITORY_URL`

2. Open the project folder:

   `cd insider-threat-detection`

3. Create a virtual environment:

   `python -m venv venv`

4. Activate it on Windows:

   `venv\Scripts\activate`

5. Install dependencies:

   `pip install -r requirements.txt`

## Configuration

Create a `.env` file in the project root and configure the environment variables required by the application.

Do not upload `.env` or actual credentials to GitHub.

## Running the Project

The dashboard can be started using:

`streamlit run src/dashboard.py`

Configure the required dataset paths and files before running the application.

## Dataset

Dataset files and generated outputs are excluded from this repository. Use an authorized dataset and configure the required file paths before running the project.

## Future Improvements

- Improve detection accuracy
- Add additional behavioural indicators
- Enhance dashboard visualizations
- Improve alert management
- Add further model evaluation and explainability features
## Author

**Saparya Swaroop**

BTech Computer Science and Engineering (AI & ML) Student

GitHub: [@saparyaswaru2006](https://github.com/saparyaswaru2006)
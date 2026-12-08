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

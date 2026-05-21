# AI-Powered Real-Time Fake News Detection System

## Overview

This project is an AI-powered Real-Time Fake News Detection System developed using Natural Language Processing (NLP), Machine Learning, Streamlit, and Power BI.

The system analyzes textual news content and predicts whether the news is:

✅ REAL NEWS  
⚠️ FAKE NEWS

The project includes:
- NLP preprocessing pipeline
- Machine learning model comparison
- Real-time prediction dashboard
- Power BI analytics visualization
- ROC-AUC and confusion matrix analysis
- Prediction history tracking
- Interactive graphs and dashboards

# Problem Statement

Fake news spreads rapidly across social media and digital platforms, making manual verification difficult.

This project aims to build an intelligent automated system capable of identifying misinformation using NLP and machine learning techniques.

Features

✅ Real-Time Fake News Prediction  
✅ NLP Text Preprocessing  
✅ TF-IDF Feature Extraction  
✅ Multiple ML Model Comparison  
✅ Streamlit Web Dashboard  
✅ Power BI Analytics  
✅ Prediction History Tracking  
✅ ROC-AUC Visualization  
✅ Confusion Matrix Analysis  
✅ Pie Charts & Histograms  
✅ Model Accuracy Comparison  
✅ Interactive Dashboard Interface  

# Technologies Used

| Technology | Usage |
|---|---|
| Python | Core Programming |
| NLP | Text Processing |
| Scikit-learn | Machine Learning |
| Streamlit | Web Deployment |
| Power BI | Dashboard Visualization |
| Pandas | Data Handling |
| Matplotlib | Visualization |
| Seaborn | Analytics |
| Plotly | Interactive Charts |
| NLTK | NLP Preprocessing |

# Project Structure

```bash
FakeNewsAI/
│
├── dataset/
│   ├── fnn_train.csv
│   ├── fnn_test.csv
│   └── fnn_dev.csv
│
├── models/
│   ├── lr_model.pkl
│   ├── fake_news_fnn_model.h5
│   └── vectorizer.pkl
│
├── notebooks/
│   └── fake_news_detection.ipynb
│
├── app/
│   └── app.py
│
├── visuals/
│   ├── accuracy_graph.png
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   ├── real_wordcloud.png
│   ├── fake_wordcloud.png
│   └── dashboard_screenshot.png
│
├── reports/
│   ├── project_report.pdf
│   ├── presentation.pptx
│   └── evaluation_notes.txt
│
├── powerbi/
│   └── FakeNewsDashboard.pbix
│
├── outputs/
│   ├── prediction_results.csv
│   ├── prediction_history.csv
│   └── accuracy_comparison.csv
│
├── requirements.txt
│
├── README.md
│
└── main.py

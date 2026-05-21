import streamlit as st
import pickle
import pandas as pd
import os
import plotly.express as px
from datetime import datetime
st.set_page_config(
    page_title="Fake News Detection AI",
    layout="wide"
)
model = pickle.load(
    open(
        "models/lr_model.pkl",
        "rb"
    )
)
vectorizer = pickle.load(
    open(
        "models/vectorizer.pkl",
        "rb"
    )
)
labels = [
    'fake',
    'real'
]
history_file = "outputs/prediction_history.csv"
st.title("AI-Powered Fake News Detection Dashboard")
st.markdown("---")
st.sidebar.title("Dashboard")
st.sidebar.info(
    "Real-Time Fake News Detection using NLP and ML"
)
news = st.text_area(
    "Enter News Content"
)
if st.button("Analyze News"):
    if news.strip() == "":
        st.warning(
            "Please enter news text."
        )
    else:
        vector = vectorizer.transform(
            [news]
        )
        prediction = model.predict(
            vector
        )
        result = labels[
            prediction[0]
        ]
        confidence = model.predict_proba(
            vector
        ).max()
        if result == 'real':
            st.success(
                f"REAL NEWS | Confidence: {confidence:.2f}"
            )
        else:
            st.error(
                f"FAKE NEWS | Confidence: {confidence:.2f}"
            )
        new_data = pd.DataFrame({
            'Timestamp': [
                datetime.now()
            ],
            'News_Content': [
                news
            ],
            'Prediction': [
                result
            ],
            'Confidence': [
                round(confidence,2)
            ]
        })
        if os.path.exists(history_file):
            old_data = pd.read_csv(history_file)
            updated_data = pd.concat(
                [old_data, new_data],
                ignore_index=True
            )
        else:
            updated_data = new_data
        updated_data.to_csv(
            history_file,
            index=False
        )
st.markdown("---")
st.subheader("Prediction History")
if os.path.exists(history_file):
    history = pd.read_csv(
        history_file
    )
    st.dataframe(history)
    total = len(history)
    real_count = len(
        history[
            history['Prediction'] == 'real'
        ]
    )
    fake_count = len(
        history[
            history['Prediction'] == 'fake'
        ]
    )
    col1, col2, col3 = st.columns(3)
    col1.metric(
        "Total Predictions",
        total
    )
    col2.metric(
        "Real News",
        real_count
    )
    col3.metric(
        "Fake News",
        fake_count
    )
    pie_data = pd.DataFrame({

        'Category': [
            'Real',
            'Fake'
        ],
        'Count': [
            real_count,
            fake_count
        ]
    })
    pie_fig = px.pie(
        pie_data,
        names='Category',
        values='Count',
        title='Real vs Fake Distribution'
    )
    st.plotly_chart(
        pie_fig,
        use_container_width=True
    )
    bar_fig = px.bar(
        pie_data,
        x='Category',
        y='Count',
        title='Prediction Counts'
    )
    st.plotly_chart(
        bar_fig,
        use_container_width=True
    )
    hist_fig = px.histogram(
        history,
        x='Confidence',
        title='Confidence Distribution'
    )
    st.plotly_chart(
        hist_fig,
        use_container_width=True
    )
st.markdown("---")
st.subheader("Model Accuracy Comparison")
if os.path.exists(
    "outputs/accuracy_comparison.csv"
):
    accuracy_df = pd.read_csv(
        "outputs/accuracy_comparison.csv"
    )
    st.dataframe(accuracy_df)
    acc_fig = px.bar(
        accuracy_df,
        x='Model',
        y='Accuracy',
        color='Model',
        title='Model Accuracy'
    )
    st.plotly_chart(
        acc_fig,
        use_container_width=True
    )
st.markdown("---")
st.subheader("Model Visualizations")
col1, col2 = st.columns(2)
with col1:
    st.image(
        "visuals/confusion_matrix.png",
        caption="Confusion Matrix"
    )
with col2:
    st.image(
        "visuals/roc_curve.png",
        caption="ROC-AUC Curve"
    )
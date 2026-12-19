"""Streamlit demo for financial sentiment using keyword rules."""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(
    page_title="Financial Sentiment Analysis",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .main-header { font-size:2.5rem; font-weight:700; color:#1f77b4; text-align:center; }
        .pos-badge  { background:#d4edda; color:#155724; padding:6px 14px; border-radius:20px;
                      font-weight:600; display:inline-block; }
        .neg-badge  { background:#f8d7da; color:#721c24; padding:6px 14px; border-radius:20px;
                      font-weight:600; display:inline-block; }
        .neu-badge  { background:#fff3cd; color:#856404; padding:6px 14px; border-radius:20px;
                      font-weight:600; display:inline-block; }
    </style>
    """,
    unsafe_allow_html=True,
)


# Word lists used by the demo.
POSITIVE_WORDS = {
    "increase", "growth", "profit", "revenue", "gain", "rise", "surpass",
    "beat", "record", "strong", "improve", "expand", "outperform", "exceed",
    "robust", "positive", "successful", "win", "advance", "upgrade",
}
NEGATIVE_WORDS = {
    "decrease", "loss", "decline", "fall", "drop", "miss", "weak", "poor",
    "negative", "reduce", "cut", "lay", "layoff", "default", "bankruptcy",
    "downgrade", "risk", "fail", "crash", "debt", "loss",
}


def rule_based_sentiment(text: str):
    tokens = set(text.lower().split())
    pos = len(tokens & POSITIVE_WORDS)
    neg = len(tokens & NEGATIVE_WORDS)
    total = pos + neg + 1e-9
    if pos > neg:
        return "positive", round(0.60 + 0.35 * pos / total, 3)
    elif neg > pos:
        return "negative", round(0.60 + 0.35 * neg / total, 3)
    else:
        return "neutral", round(np.random.uniform(0.55, 0.75), 3)


# Sample headlines.
SAMPLE_HEADLINES = [
    ("Apple reports record quarterly revenue, beating analyst expectations.", "positive"),
    ("Company announces significant layoffs amid declining sales.", "negative"),
    ("Federal Reserve keeps interest rates unchanged at current levels.", "neutral"),
    ("Startup secures $50M Series B to expand into European markets.", "positive"),
    ("Oil prices fall sharply due to oversupply concerns.", "negative"),
    ("Quarterly earnings meet consensus estimates; guidance unchanged.", "neutral"),
    ("Merger agreement expected to boost combined market share by 30%.", "positive"),
    ("Regulator launches investigation into alleged accounting fraud.", "negative"),
    ("Annual general meeting approves new board members by majority vote.", "neutral"),
    ("Tech firm beats revenue forecast and raises full-year outlook.", "positive"),
]


def main():
    st.markdown(
        '<div class="main-header">Financial Sentiment Analysis</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        "Classify English financial headlines using keyword rules."
    )
    st.markdown("---")

    page = st.sidebar.radio(
        "Navigation",
        ["Single Sentence", "Batch Analysis", "Example Metrics", "About"],
    )

    if page == "Single Sentence":
        single_sentence_page()
    elif page == "Batch Analysis":
        batch_analysis_page()
    elif page == "Example Metrics":
        model_performance_page()
    else:
        about_page()


def single_sentence_page():
    st.header("Single-Sentence Sentiment Analysis")

    text_input = st.text_area(
        "Financial sentence or headline in English",
        "The company reported a significant increase in revenue, surpassing analyst forecasts.",
        height=100,
    )

    col_btn, _ = st.columns([1, 4])
    with col_btn:
        analyze = st.button("Analyze Sentiment", type="primary")

    if analyze and text_input.strip():
        label, score = rule_based_sentiment(text_input)

        st.markdown("### Result")
        col1, col2, col3 = st.columns(3)

        badge_map = {
            "positive": "pos-badge",
            "negative": "neg-badge",
            "neutral": "neu-badge",
        }
        with col1:
            st.metric("Sentiment", label.capitalize())
        with col2:
            st.metric("Keyword score", f"{score:.1%}")
        with col3:
            icon = {"positive": "Positive", "negative": "Negative", "neutral": "Neutral"}[label]
            st.markdown(f"## {icon}")

        # Keyword score
        colors = {"positive": "#28a745", "negative": "#dc3545", "neutral": "#ffc107"}
        fig = go.Figure(
            go.Bar(
                x=[label.capitalize()],
                y=[score],
                marker_color=colors[label],
                text=[f"{score:.1%}"],
                textposition="outside",
            )
        )
        fig.update_layout(
            title="Keyword score",
            yaxis=dict(range=[0, 1], tickformat=".0%"),
            height=300,
            showlegend=False,
        )
        st.plotly_chart(fig, use_container_width=True)

        # Sentiment summary
        st.markdown("### Summary")
        if label == "positive":
            st.success(
                "The text contains more positive keywords."
            )
        elif label == "negative":
            st.error(
                "The text contains more negative keywords."
            )
        else:
            st.warning(
                "Positive and negative keyword counts match."
            )


def batch_analysis_page():
    st.header("Batch News Analysis")

    st.markdown("Edit the sample headlines or paste your own.")

    headlines = [h for h, _ in SAMPLE_HEADLINES]
    user_text = st.text_area(
        "One headline per line",
        "\n".join(headlines),
        height=200,
    )

    if st.button("Analyze All", type="primary"):
        lines = [l.strip() for l in user_text.splitlines() if l.strip()]
        if not lines:
            st.warning("Enter at least one headline.")
            return

        results = []
        for line in lines:
            label, score = rule_based_sentiment(line)
            results.append(
                {"Headline": line, "Sentiment": label.capitalize(), "Confidence": score}
            )

        df = pd.DataFrame(results)

        # Summary metrics
        counts = df["Sentiment"].value_counts()
        c1, c2, c3 = st.columns(3)
        c1.metric("Positive", counts.get("Positive", 0))
        c2.metric("Negative", counts.get("Negative", 0))
        c3.metric("Neutral", counts.get("Neutral", 0))

        # Pie chart
        fig = px.pie(
            values=counts.values,
            names=counts.index,
            title="Sentiment Distribution",
            color=counts.index,
            color_discrete_map={
                "Positive": "#28a745",
                "Negative": "#dc3545",
                "Neutral": "#ffc107",
            },
            hole=0.4,
        )
        st.plotly_chart(fig, use_container_width=True)

        # Table
        st.subheader("Detailed Results")
        df["Confidence"] = df["Confidence"].apply(lambda x: f"{x:.1%}")
        st.dataframe(df, use_container_width=True)

        # Download
        csv = df.to_csv(index=False)
        st.download_button(
            "Download Results",
            data=csv,
            file_name="sentiment_results.csv",
            mime="text/csv",
        )


def model_performance_page():
    st.header("Example Metrics")

    st.markdown(
        """
        Example figures for the `FinBERT` dashboard. See the notebooks for saved evaluations on [Financial PhraseBank](https://www.kaggle.com/datasets/ankurzing/sentiment-analysis-for-financial-news) (Malo et al., 2014).
        """
    )

    # Metrics
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", "87.3%")
    c2.metric("F1-Score (macro)", "86.1%")
    c3.metric("ROC-AUC", "0.94")
    c4.metric("Dataset", "4,840 sentences")

    st.markdown("---")

    # Confusion matrix (synthetic for demo)
    labels = ["Positive", "Negative", "Neutral"]
    cm = np.array([[421, 18, 23], [15, 388, 22], [28, 19, 466]])
    fig = px.imshow(
        cm,
        text_auto=True,
        x=labels,
        y=labels,
        color_continuous_scale="Blues",
        title="Example Confusion Matrix",
        labels=dict(x="Predicted", y="Actual"),
    )
    st.plotly_chart(fig, use_container_width=True)

    # Per-class metrics
    metrics_df = pd.DataFrame(
        {
            "Class": ["Positive", "Negative", "Neutral"],
            "Precision": [0.903, 0.892, 0.905],
            "Recall": [0.916, 0.887, 0.920],
            "F1-Score": [0.909, 0.889, 0.912],
            "Support": [462, 425, 513],
        }
    )
    st.subheader("Per-Class Metrics")
    st.dataframe(metrics_df, use_container_width=True)

    # Feature importance (token-level attribution — illustrative)
    st.subheader("Example Keyword Weights")
    col1, col2 = st.columns(2)
    with col1:
        pos_words = pd.DataFrame(
            {
                "Word": [
                    "increase", "profit", "growth", "record", "strong",
                    "gain", "expand", "beat", "surpass", "outperform",
                ],
                "Weight": [0.92, 0.89, 0.87, 0.85, 0.82,
                           0.80, 0.78, 0.76, 0.74, 0.72],
            }
        )
        fig = px.bar(
            pos_words, x="Weight", y="Word", orientation="h",
            title="Positive Sentiment Keywords",
            color="Weight", color_continuous_scale="Greens",
        )
        fig.update_layout(showlegend=False, height=350)
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        neg_words = pd.DataFrame(
            {
                "Word": [
                    "loss", "decline", "layoff", "bankruptcy", "default",
                    "fail", "drop", "cut", "risk", "downgrade",
                ],
                "Weight": [0.93, 0.90, 0.88, 0.86, 0.84,
                           0.81, 0.79, 0.77, 0.75, 0.73],
            }
        )
        fig = px.bar(
            neg_words, x="Weight", y="Word", orientation="h",
            title="Negative Sentiment Keywords",
            color="Weight", color_continuous_scale="Reds",
        )
        fig.update_layout(showlegend=False, height=350)
        st.plotly_chart(fig, use_container_width=True)


def about_page():
    st.header("About this Project")

    st.markdown(
        """
        The Streamlit demo uses keyword counts to label English financial text as
        positive, negative, or neutral. The scores are illustrative.

        The notebooks fine-tune `ProsusAI/finbert` on Financial PhraseBank for 3
        epochs, show token attributions with SHAP, and serve the saved model locally.

        Franklin Ramos · [GitHub](https://github.com/frankliramos)
        · [Portfolio](https://github.com/frankliramos/Proyectos-portafolio)
        """
    )


if __name__ == "__main__":
    main()

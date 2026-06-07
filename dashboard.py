import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import os


class Dashboard:

    def __init__(self):

        file_path = (
            "data/processed/"
            "sentiment_analysis.csv"
        )

        if not os.path.exists(file_path):

            st.error(
                "sentiment_analysis.csv not found.\n"
                "Run preprocess.py and "
                "sentiment_analysis.py first."
            )

            st.stop()

        self.df = pd.read_csv(file_path)

    def sidebar_filters(self):

        st.sidebar.title("Filters")

        # Detect sentiment column
        sentiment_col = (
            "predicted_sentiment"
            if "predicted_sentiment"
            in self.df.columns
            else "sentiment"
        )

        sentiments = (
            self.df[sentiment_col]
            .dropna()
            .unique()
            .tolist()
        )

        selected_sentiments = (
            st.sidebar.multiselect(
                "Select Sentiment",
                sentiments,
                default=sentiments
            )
        )

        filtered_df = self.df[
            self.df[sentiment_col]
            .isin(selected_sentiments)
        ]

        return filtered_df, sentiment_col

    def show_summary(self, df):

        st.subheader(
            "Dataset Overview"
        )

        c1, c2 = st.columns(2)

        c1.metric(
            "Total Posts",
            len(df)
        )

        c2.metric(
            "Columns",
            len(df.columns)
        )

    def show_dataset(self, df):

        st.subheader(
            "Dataset Preview"
        )

        st.dataframe(df.head(20))

    def sentiment_distribution(
        self,
        df,
        sentiment_col
    ):

        st.subheader(
            "Sentiment Distribution"
        )

        counts = (
            df[sentiment_col]
            .value_counts()
        )

        fig, ax = plt.subplots(
            figsize=(8, 5)
        )

        counts.plot(
            kind="bar",
            ax=ax
        )

        ax.set_xlabel(
            "Sentiment"
        )

        ax.set_ylabel(
            "Count"
        )

        st.pyplot(fig)

    def wordcloud_chart(
        self,
        df
    ):

        st.subheader(
            "Word Cloud"
        )

        if "clean_text" not in df.columns:
            st.warning(
                "clean_text column missing"
            )
            return

        text = " ".join(
            df["clean_text"]
            .astype(str)
        )

        wordcloud = WordCloud(
            width=1200,
            height=500,
            background_color="white"
        ).generate(text)

        fig, ax = plt.subplots(
            figsize=(12, 6)
        )

        ax.imshow(
            wordcloud,
            interpolation="bilinear"
        )

        ax.axis("off")

        st.pyplot(fig)

    def run_dashboard(self):

        st.title(
            "📱 Social Media "
            "Sentiment Analysis Dashboard"
        )

        st.write(
            "Analyze sentiment patterns "
            "in smartphone brand discussions"
        )

        filtered_df, sentiment_col = (
            self.sidebar_filters()
        )

        self.show_summary(
            filtered_df
        )

        self.show_dataset(
            filtered_df
        )

        self.sentiment_distribution(
            filtered_df,
            sentiment_col
        )

        self.wordcloud_chart(
            filtered_df
        )


def main():

    dashboard = Dashboard()

    dashboard.run_dashboard()


if __name__ == "__main__":
    main()
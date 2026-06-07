import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import os


class SentimentVisualizer:

    def __init__(self):

        os.makedirs(
            "outputs/graphs",
            exist_ok=True
        )

    def sentiment_distribution(self, df):

        sentiment_counts = (
            df["sentiment"]
            .value_counts()
        )

        plt.figure(figsize=(8, 5))

        sentiment_counts.plot(
            kind="bar"
        )

        plt.title(
            "Overall Sentiment Distribution"
        )

        plt.xlabel("Sentiment")
        plt.ylabel("Count")

        plt.tight_layout()

        plt.savefig(
            "outputs/graphs/"
            "sentiment_distribution.png"
        )

        plt.close()

        print(
            "Saved: sentiment_distribution.png"
        )

    def brand_sentiment_comparison(self, df):

        brand_sentiment = pd.crosstab(
            df["brand"],
            df["sentiment"]
        )

        brand_sentiment.plot(
            kind="bar",
            figsize=(10, 6)
        )

        plt.title(
            "Brand Sentiment Comparison"
        )

        plt.xlabel("Brand")
        plt.ylabel("Count")

        plt.tight_layout()

        plt.savefig(
            "outputs/graphs/"
            "brand_sentiment_comparison.png"
        )

        plt.close()

        print(
            "Saved:"
            " brand_sentiment_comparison.png"
        )

    def sentiment_pie_chart(self, df):

        sentiment_counts = (
            df["sentiment"]
            .value_counts()
        )

        plt.figure(figsize=(8, 8))

        plt.pie(
            sentiment_counts,
            labels=sentiment_counts.index,
            autopct="%1.1f%%"
        )

        plt.title(
            "Sentiment Percentage"
        )

        plt.savefig(
            "outputs/graphs/"
            "sentiment_pie_chart.png"
        )

        plt.close()

        print(
            "Saved:"
            " sentiment_pie_chart.png"
        )

    def wordcloud_visualization(self, df):

        text = " ".join(
            df["clean_text"]
            .astype(str)
        )

        wordcloud = WordCloud(
            width=1000,
            height=500,
            background_color="white"
        ).generate(text)

        plt.figure(figsize=(12, 6))

        plt.imshow(
            wordcloud,
            interpolation="bilinear"
        )

        plt.axis("off")

        plt.title(
            "Most Common Words"
        )

        plt.tight_layout()

        plt.savefig(
            "outputs/graphs/"
            "wordcloud.png"
        )

        plt.close()

        print("Saved: wordcloud.png")

    def monthly_sentiment_trend(
        self,
        df
    ):

        df["date"] = pd.to_datetime(
            df["date"]
        )

        df["month"] = (
            df["date"]
            .dt.to_period("M")
            .astype(str)
        )

        trend = (
            df.groupby(
                ["month", "sentiment"]
            )
            .size()
            .unstack(fill_value=0)
        )

        trend.plot(
            figsize=(12, 6)
        )

        plt.title(
            "Monthly Sentiment Trend"
        )

        plt.xlabel("Month")
        plt.ylabel("Count")

        plt.xticks(rotation=45)

        plt.tight_layout()

        plt.savefig(
            "outputs/graphs/"
            "monthly_sentiment_trend.png"
        )

        plt.close()

        print(
            "Saved:"
            " monthly_sentiment_trend.png"
        )

    def generate_all_visualizations(
        self,
        df
    ):

        print(
            "\nGenerating Visualizations..."
        )

        self.sentiment_distribution(df)

        self.brand_sentiment_comparison(df)

        self.sentiment_pie_chart(df)

        self.wordcloud_visualization(df)

        self.monthly_sentiment_trend(df)

        print(
            "\nAll graphs generated "
            "successfully."
        )


if __name__ == "__main__":

    file_path = (
        "data/raw/twitter_training.csv"
    )

    df = pd.read_csv(file_path)

    visualizer = SentimentVisualizer()

    visualizer.generate_all_visualizations(df)
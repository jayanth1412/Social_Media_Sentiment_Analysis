import pandas as pd
import os
import nltk

from nltk.sentiment import (
    SentimentIntensityAnalyzer
)

from textblob import TextBlob


class SentimentAnalyzer:

    def __init__(self):

        nltk.download(
            "vader_lexicon"
        )

        self.vader = (
            SentimentIntensityAnalyzer()
        )

    def get_sentiment(
        self,
        text
    ):

        if pd.isna(text):
            return "Neutral"

        score = (
            self.vader
            .polarity_scores(str(text))
        )

        compound = score["compound"]

        if compound >= 0.05:
            return "Positive"

        elif compound <= -0.05:
            return "Negative"

        else:
            return "Neutral"

    def get_polarity(
        self,
        text
    ):

        if pd.isna(text):
            return 0

        return (
            TextBlob(
                str(text)
            )
            .sentiment
            .polarity
        )

    def analyze_dataset(
        self,
        df
    ):

        print(
            "\nPerforming "
            "sentiment analysis..."
        )

        if "clean_text" not in df.columns:

            raise ValueError(
                "clean_text column "
                "not found. "
                "Run preprocess.py first."
            )

        df["predicted_sentiment"] = (
            df["clean_text"]
            .apply(self.get_sentiment)
        )

        df["polarity_score"] = (
            df["clean_text"]
            .apply(self.get_polarity)
        )

        return df

    def save_results(
        self,
        df
    ):

        os.makedirs(
            "data/processed",
            exist_ok=True
        )

        output_path = (
            "data/processed/"
            "sentiment_analysis.csv"
        )

        df.to_csv(
            output_path,
            index=False
        )

        print(
            f"\nSaved file:"
            f" {output_path}"
        )


if __name__ == "__main__":

    input_file = (
        "data/processed/"
        "cleaned_social_media_data.csv"
    )

    try:

        df = pd.read_csv(
            input_file
        )

        print(
            "\nDataset loaded "
            "successfully."
        )

        analyzer = (
            SentimentAnalyzer()
        )

        df = (
            analyzer
            .analyze_dataset(df)
        )

        analyzer.save_results(df)

        print(
            "\nSentiment "
            "Analysis Complete"
        )

        print(df.head())

    except Exception as e:

        print("\nERROR:")
        print(e)


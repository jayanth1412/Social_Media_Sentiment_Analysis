import pandas as pd
import re
import string
import os
import nltk

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize


class TextPreprocessor:

    def __init__(self):

        nltk.download("punkt")
        nltk.download("stopwords")

        self.stop_words = set(
            stopwords.words("english")
        )

    def clean_text(self, text):

        if pd.isna(text):
            return ""

        text = str(text).lower()

        # remove urls
        text = re.sub(
            r"http\S+|www\S+",
            "",
            text
        )

        # remove mentions
        text = re.sub(
            r"@\w+",
            "",
            text
        )

        # remove hashtags
        text = re.sub(
            r"#\w+",
            "",
            text
        )

        # remove numbers
        text = re.sub(
            r"\d+",
            "",
            text
        )

        # remove punctuation
        text = text.translate(
            str.maketrans(
                "",
                "",
                string.punctuation
            )
        )

        # tokenize
        tokens = word_tokenize(text)

        # remove stopwords
        filtered_words = [
            word
            for word in tokens
            if word not in self.stop_words
        ]

        clean_sentence = " ".join(
            filtered_words
        )

        return clean_sentence

    def preprocess_dataset(self, df):

        print("Cleaning text data...")

        # detect text column automatically
        if "text" in df.columns:
            text_column = "text"

        elif "Text" in df.columns:
            text_column = "Text"

        else:
            # fallback for twitter_training.csv
            text_column = df.columns[-1]

        print(
            f"Using text column: "
            f"{text_column}"
        )

        df["clean_text"] = (
            df[text_column]
            .apply(self.clean_text)
        )

        return df

    def save_processed_data(self, df):

        os.makedirs(
            "data/processed",
            exist_ok=True
        )

        output_path = (
            "data/processed/"
            "cleaned_social_media_data.csv"
        )

        df.to_csv(
            output_path,
            index=False
        )

        print(
            f"Processed data saved to: "
            f"{output_path}"
        )


if __name__ == "__main__":

    input_file = (
        "data/raw/twitter_training.csv"
    )

    try:

        df = pd.read_csv(input_file)

        print(
            "\nDataset loaded successfully."
        )

        print(
            "\nColumns found:"
        )

        print(df.columns)

        processor = TextPreprocessor()

        df = processor.preprocess_dataset(df)

        processor.save_processed_data(df)

        print(
            "\nPreprocessing Complete"
        )

        print(df.head())

    except Exception as e:

        print("\nERROR:")
        print(e)
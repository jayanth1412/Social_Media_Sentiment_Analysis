from src.data_collection import SocialMediaDataGenerator
from src.preprocess import TextPreprocessor
from src.sentiment_analysis import SentimentAnalyzer
from src.visualization import SentimentVisualizer

import nltk
import os


def download_nltk_resources():

    nltk.download("punkt")
    nltk.download("stopwords")
    nltk.download("vader_lexicon")


def main():

    print("=" * 60)
    print("SOCIAL MEDIA SENTIMENT ANALYSIS")
    print("=" * 60)

    # Create required folders
    os.makedirs("data/raw", exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)
    os.makedirs("outputs/graphs", exist_ok=True)

    # Download NLTK packages
    print("\nDownloading NLTK resources...")
    download_nltk_resources()

    try:
        # -------------------------
        # STEP 1: Generate Dataset
        # -------------------------

        print("\nSTEP 1: Generating dataset...")

        generator = SocialMediaDataGenerator(
            num_posts=3000
        )

        df = generator.generate_dataset()

        print("Dataset generated successfully.")

        # -------------------------
        # STEP 2: Preprocessing
        # -------------------------

        print("\nSTEP 2: Cleaning text...")

        processor = TextPreprocessor()

        df = processor.preprocess_dataset(df)

        processor.save_processed_data(df)

        print("Text preprocessing complete.")

        # -------------------------
        # STEP 3: Sentiment
        # -------------------------

        print("\nSTEP 3: Sentiment analysis...")

        analyzer = SentimentAnalyzer()

        df = analyzer.analyze_sentiment(df)

        analyzer.save_results(df)

        print("Sentiment analysis complete.")

        # -------------------------
        # STEP 4: Visualization
        # -------------------------

        print("\nSTEP 4: Generating graphs...")

        visualizer = SentimentVisualizer()

        visualizer.generate_all_visualizations(df)

        print("Graphs generated successfully.")

        print("\n" + "=" * 60)
        print("PROJECT EXECUTED SUCCESSFULLY")
        print("=" * 60)

        print("\nGenerated Files:")
        print("✔ data/raw/social_media_data.csv")
        print(
            "✔ data/processed/"
            "cleaned_social_media_data.csv"
        )
        print(
            "✔ data/processed/"
            "sentiment_analysis.csv"
        )
        print("✔ outputs/graphs/")

    except Exception as e:

        print("\nERROR OCCURRED:")
        print(e)


if __name__ == "__main__":
    main()
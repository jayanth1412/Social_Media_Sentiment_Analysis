import pandas as pd
import random
from datetime import datetime, timedelta
import os


class SocialMediaDataGenerator:
    def __init__(self, num_posts=2000):
        self.num_posts = num_posts

        self.brands = [
            "Apple",
            "Samsung",
            "OnePlus",
            "Xiaomi"
        ]

        self.positive_templates = [
            "I absolutely love my {} phone!",
            "{} camera quality is amazing",
            "{} battery backup is fantastic",
            "Best smartphone experience with {}",
            "{} performance is super smooth",
            "Really impressed with {} update",
            "{} display quality looks premium",
            "{} customer support is excellent",
            "My new {} phone is awesome",
            "{} delivers excellent performance",
            "{} design looks beautiful",
            "Fast charging on {} is amazing",
            "{} software feels very optimized",
            "{} gaming experience is excellent",
            "{} smartphone is worth the money"
        ]

        self.negative_templates = [
            "{} battery drains too fast",
            "Very disappointed with {} update",
            "{} camera quality is poor",
            "{} heating issue is terrible",
            "{} customer support is bad",
            "Worst experience with {} smartphone",
            "{} lags a lot",
            "{} performance feels slow",
            "{} phone hangs frequently",
            "{} charging speed is disappointing",
            "{} software experience is frustrating",
            "{} network issue is annoying",
            "{} speaker quality is bad",
            "{} phone price is too high",
            "{} update ruined my experience"
        ]

        self.neutral_templates = [
            "{} launched a new update",
            "Thinking of buying a {} smartphone",
            "{} phone price looks reasonable",
            "{} camera looks decent",
            "{} released a new model",
            "Using {} phone for daily tasks",
            "{} battery performance is okay",
            "{} software is average",
            "Comparing {} with other brands",
            "{} display looks good enough",
            "{} smartphone sales increased",
            "Reading reviews about {}",
            "{} is trending online",
            "Watching {} phone reviews",
            "{} features seem interesting"
        ]

    def generate_random_date(self):
        start_date = datetime.now() - timedelta(days=180)
        random_days = random.randint(0, 180)

        random_date = start_date + timedelta(days=random_days)

        return random_date.strftime("%Y-%m-%d")

    def create_post(self):

        brand = random.choice(self.brands)

        sentiment_type = random.choice([
            "positive",
            "negative",
            "neutral"
        ])

        if sentiment_type == "positive":
            text = random.choice(
                self.positive_templates
            ).format(brand)

        elif sentiment_type == "negative":
            text = random.choice(
                self.negative_templates
            ).format(brand)

        else:
            text = random.choice(
                self.neutral_templates
            ).format(brand)

        username = f"user_{random.randint(1000,9999)}"

        return {
            "username": username,
            "brand": brand,
            "text": text,
            "date": self.generate_random_date()
        }

    def generate_dataset(self):

        data = []

        for _ in range(self.num_posts):
            data.append(self.create_post())

        df = pd.DataFrame(data)

        os.makedirs("data/raw", exist_ok=True)

        output_path = "data/raw/twitter_training.csv"

        df.to_csv(output_path, index=False)

        print(f"Dataset saved to: {output_path}")
        print(f"Total posts generated: {len(df)}")

        return df


if __name__ == "__main__":
    generator = SocialMediaDataGenerator(
        num_posts=3000
    )

    generator.generate_dataset()
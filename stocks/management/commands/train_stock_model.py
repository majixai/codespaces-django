import os
from django.core.management.base import BaseCommand, CommandError
from django.conf import settings

from stocks.ml import trainer


class Command(BaseCommand):
    help = "Train a simple stock forecasting model for a given ticker and save it"

    def add_arguments(self, parser):
        parser.add_argument("ticker", type=str, help="Ticker symbol to train on")
        parser.add_argument("--period", type=str, default="1y", help="yfinance period string (default: 1y)")

    def handle(self, *args, **options):
        ticker = options["ticker"].upper()
        period = options.get("period")
        model_dir = os.path.join(settings.BASE_DIR, "stocks", "models")
        model_path = os.path.join(model_dir, f"{ticker}_model.joblib")
        try:
            saved = trainer.train_and_save(ticker, model_path, period=period)
        except Exception as e:
            raise CommandError(f"Training failed: {e}")
        self.stdout.write(self.style.SUCCESS(f"Model saved to {saved}"))

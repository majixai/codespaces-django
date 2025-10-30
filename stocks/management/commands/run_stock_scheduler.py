import os
import logging
from django.core.management.base import BaseCommand
from django.conf import settings

from apscheduler.schedulers.blocking import BlockingScheduler
from stocks.ml import trainer

LOG = logging.getLogger(__name__)


def retrain_job(ticker: str, period: str = "1y"):
    model_dir = os.path.join(settings.BASE_DIR, "stocks", "models")
    model_path = os.path.join(model_dir, f"{ticker}_model.joblib")
    try:
        trainer.train_and_save(ticker, model_path, period=period)
        LOG.info("Retrained %s -> %s", ticker, model_path)
    except Exception as e:
        LOG.exception("Retraining failed for %s: %s", ticker, e)


class Command(BaseCommand):
    help = "Run a simple scheduler to retrain stock models on a schedule (APScheduler)"

    def add_arguments(self, parser):
        parser.add_argument("--tickers", nargs="+", default=["AAPL"], help="Tickers to retrain")
        parser.add_argument("--interval-minutes", type=int, default=1440, help="Minutes between retrains (default: 1440 = daily)")

    def handle(self, *args, **options):
        tickers = options["tickers"]
        minutes = options["interval_minutes"]

        scheduler = BlockingScheduler()
        for t in tickers:
            scheduler.add_job(retrain_job, "interval", minutes=minutes, args=[t], kwargs={"period": "1y"})

        LOG.info("Starting scheduler for tickers: %s (every %s minutes)", tickers, minutes)
        try:
            scheduler.start()
        except (KeyboardInterrupt, SystemExit):
            LOG.info("Scheduler stopped by user")

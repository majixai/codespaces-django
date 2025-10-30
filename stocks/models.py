from django.db import models


class StockModelRecord(models.Model):
    ticker = models.CharField(max_length=16)
    model_path = models.CharField(max_length=512)
    created_at = models.DateTimeField(auto_now_add=True)
    active = models.BooleanField(default=False)

    def __str__(self):
        return f"{self.ticker} @ {self.created_at.isoformat()}"

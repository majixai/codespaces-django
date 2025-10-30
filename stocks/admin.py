from django.contrib import admin
from .models import StockModelRecord


@admin.register(StockModelRecord)
class StockModelRecordAdmin(admin.ModelAdmin):
    list_display = ("ticker", "model_path", "created_at")
    readonly_fields = ("created_at",)
    list_filter = ("ticker", "active")
    list_display = ("ticker", "model_path", "active", "created_at")

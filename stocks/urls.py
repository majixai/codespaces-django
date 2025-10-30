from django.urls import path
from . import views

app_name = "stocks"

urlpatterns = [
    path("", views.IndexView.as_view(), name="index"),
    path("train/<str:ticker>/", views.TrainView.as_view(), name="train"),
    path("<str:ticker>/", views.TickerDetailView.as_view(), name="detail"),
    # API endpoints
    path("api/scan/", views.APIScanView.as_view(), name="api_scan"),
    path("api/report/", views.APIReportView.as_view(), name="api_report"),
    path("api/promote/", views.APIPromoteModelView.as_view(), name="api_promote"),
    path("api/genai/", views.APIGenAIView.as_view(), name="api_genai"),
]

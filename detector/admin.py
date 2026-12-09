from django.contrib import admin
from .models import Experiment

@admin.register(Experiment)
class ExperimentAdmin(admin.ModelAdmin):
    list_display = ("id", "name", "created_at", "dataset_real_count", "dataset_fake_count", "test_count")
    list_filter = ("created_at",)
    readonly_fields = ("created_at", "dataset_fingerprint", "metrics", "qaoa_result", "configuration")

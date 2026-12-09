from django.db import models


class Experiment(models.Model):
    """Immutable record of one reproducible training/evaluation run."""
    created_at = models.DateTimeField(auto_now_add=True)
    name = models.CharField(max_length=160, default="QAOA feature-selection experiment")
    dataset_fingerprint = models.CharField(max_length=64)
    dataset_real_count = models.PositiveIntegerField(default=0)
    dataset_fake_count = models.PositiveIntegerField(default=0)
    train_count = models.PositiveIntegerField(default=0)
    test_count = models.PositiveIntegerField(default=0)
    random_seed = models.PositiveIntegerField(default=42)
    metrics = models.JSONField(default=dict)
    qaoa_result = models.JSONField(default=dict)
    configuration = models.JSONField(default=dict)
    model_file = models.CharField(max_length=255, blank=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return f"{self.name} ({self.created_at:%Y-%m-%d %H:%M})"

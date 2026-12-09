from django.db import migrations, models

class Migration(migrations.Migration):
    initial = True
    dependencies = []
    operations = [
        migrations.CreateModel(
            name="Experiment",
            fields=[
                ("id", models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name="ID")),
                ("created_at", models.DateTimeField(auto_now_add=True)),
                ("name", models.CharField(default="QAOA feature-selection experiment", max_length=160)),
                ("dataset_fingerprint", models.CharField(max_length=64)),
                ("dataset_real_count", models.PositiveIntegerField(default=0)),
                ("dataset_fake_count", models.PositiveIntegerField(default=0)),
                ("train_count", models.PositiveIntegerField(default=0)),
                ("test_count", models.PositiveIntegerField(default=0)),
                ("random_seed", models.PositiveIntegerField(default=42)),
                ("metrics", models.JSONField(default=dict)),
                ("qaoa_result", models.JSONField(default=dict)),
                ("configuration", models.JSONField(default=dict)),
                ("model_file", models.CharField(blank=True, max_length=255)),
            ],
            options={"ordering": ["-created_at"]},
        ),
    ]

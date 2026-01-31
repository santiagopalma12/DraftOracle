"""
Celery background tasks.
"""
from celery import Celery

from config.settings import get_settings

settings = get_settings()

app = Celery(
    "draftoracle",
    broker=settings.database.redis_url.replace("/0", "/1"),  # Use DB 1 for broker
    backend=settings.database.redis_url.replace("/0", "/2"), # Use DB 2 for results
)

app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
)

if __name__ == "__main__":
    app.start()

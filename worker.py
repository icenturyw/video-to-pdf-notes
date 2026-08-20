import logging
import os

from app import create_app
from app.worker import run_worker


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


if __name__ == "__main__":
    os.environ.setdefault("APP_START_WORKER", "false")
    os.environ.setdefault("APP_DEBUG", "false")
    app = create_app(start_worker_thread=False)
    run_worker(app)

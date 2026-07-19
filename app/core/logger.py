import logging
import os

os.makedirs("logs", exist_ok=True)

logger = logging.getLogger("medical_ai")

logger.setLevel(logging.INFO)

formatter = logging.Formatter(
    "%(asctime)s | %(levelname)s | %(message)s"
)

file_handler = logging.FileHandler(
    "logs/app.log"
)

file_handler.setFormatter(formatter)

logger.addHandler(file_handler)
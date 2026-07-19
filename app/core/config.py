from pathlib import Path
from typing import ClassVar

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    BASE_DIR: ClassVar[Path] = Path(__file__).resolve().parent.parent.parent
    MODEL_PATH: ClassVar[Path] = BASE_DIR / "models" / "best_model.pth"

    IMAGE_SIZE: int = 224
    MODEL_VERSION: str = "1.0.0"
    MAX_FILE_SIZE: int = 20 * 1024 * 1024
    DEVICE: str = "auto"

    IMAGE_MEAN: list[float] = [0.485, 0.456, 0.406]
    IMAGE_STD: list[float] = [0.229, 0.224, 0.225]


settings = Settings()
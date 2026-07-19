import torch
import torch.nn.functional as F

from .model import get_model
from .core.config import settings
from torchvision import transforms

from .model import get_model
from .config import *
import time

device="cuda" if torch.cuda.is_available() else "cpu"

model=get_model()

model.load_state_dict(
    torch.load(
        settings.MODEL_PATH,
        map_location=device
    )
)

model.to(device)

model.eval()

transform = transforms.Compose([
    transforms.Resize(
        (
            settings.IMAGE_SIZE,
            settings.IMAGE_SIZE
        )
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

start = time.perf_counter()
def predict(image):

    image=image.convert("RGB")

    tensor=transform(image).unsqueeze(0).to(device)

    with torch.no_grad():

        output=model(tensor)

        prob=F.softmax(output,1)

        confidence,pred=torch.max(prob,1)

    return {
        "prediction": CLASSES[pred.item()],
        "confidence": round(confidence.item()*100,2),
        "processing_time_ms": round(elapsed,2),
        "model_version": settings.MODEL_VERSION
    }
    
elapsed = (
    time.perf_counter() - start
) * 1000
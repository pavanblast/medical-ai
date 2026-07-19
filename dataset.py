from torchvision import datasets, transforms
from torch.utils.data import DataLoader

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(10),
    transforms.RandomAffine(
        degrees=0,
        translate=(0.05, 0.05),
        scale=(0.95, 1.05)
    ),
    transforms.ColorJitter(
        brightness=0.1,
        contrast=0.1
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

def get_loaders():

    train_dataset = datasets.ImageFolder(
        r"D:\Desktop\Models\chest_xray\chest_xray\train",
        transform=train_transform
    )

    val_dataset = datasets.ImageFolder(
        r"D:\Desktop\Models\chest_xray\chest_xray\val",
        transform=test_transform
    )

    test_dataset = datasets.ImageFolder(
        r"D:\Desktop\Models\chest_xray\chest_xray\test",
        transform=test_transform
    )

    train_loader = DataLoader(train_dataset,
                              batch_size=32,
                              shuffle=True)

    val_loader = DataLoader(val_dataset,
                            batch_size=32)

    test_loader = DataLoader(test_dataset,
                             batch_size=32)

    return train_loader,val_loader,test_loader
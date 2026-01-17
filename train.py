import os
import pandas as pd
from torchvision import transforms
from torch.utils.data import DataLoader
import torch
import torch.nn as nn
from torchvision import models
import torch.optim as optim


print("Cats:", len(os.listdir("train/cats")))
print("Dogs:", len(os.listdir("train/dogs")))

paths = []
labels = []

for fname in os.listdir("train/cats"):
    paths.append(os.path.join("train/cats", fname))
    labels.append(0)

for fname in os.listdir("train/dogs"):
    paths.append(os.path.join("train/dogs", fname))
    labels.append(1)

df = pd.DataFrame({
    "path": paths,
    "label": labels
})

print(df.head())
print("Total images:", len(df))

from sklearn.model_selection import train_test_split

train_df,val_df=train_test_split(
    df,
    test_size=0.2,
    stratify=df['label'],
    random_state=42
)

print("Train: ",len(train_df))
print("Val: ",len(val_df))

from torch.utils.data import Dataset
from PIL import Image

class CatsDogsDataset(Dataset):
    def __init__(self, df, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_path = self.df.loc[idx, "path"]
        label = self.df.loc[idx, "label"]

        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, label


train_transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
])

val_transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
])


train_dataset=CatsDogsDataset(train_df,train_transform)
val_dataset=CatsDogsDataset(val_df,val_transform)

train_loader=DataLoader(train_dataset,batch_size=32,shuffle=True,num_workers=2)
val_loader=DataLoader(val_dataset,batch_size=32,shuffle=False,num_workers=2)

device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device: ",device)

model=models.resnet18(pretrained=True)

for name,param in model.named_parameters():
  if "layer4" in name:
    param.requires_grad=True
  else:
    param.requires_grad=False

model.fc=nn.Linear(model.fc.in_features,2)
model=model.to(device)

criterion = nn.CrossEntropyLoss()

optimizer=optim.Adam(filter(lambda p: p.requires_grad,model.parameters()),lr=0.0001)

best_val_acc=0

epochs=5

for epoch in range(epochs):
  model.train()
  train_loss=0

  for images,labels in train_loader:
    images,labels=images.to(device),labels.to(device)

    outputs=model(images)
    loss=criterion(outputs,labels)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    train_loss +=loss.item()

  model.eval()
  correct=0
  total=0

  with torch.no_grad():
    for images,labels in val_loader:
      images, labels = images.to(device), labels.to(device)
      outputs = model(images)

      _, preds=torch.max(outputs,1)
      total+=labels.size(0)
      correct+=(preds==labels).sum().item()

  val_acc = 100 * correct / total

  print(f"Epoch [{epoch+1}/{epochs}] | Train Loss: {train_loss:.3f} | Val Acc: {val_acc:.2f}%")

if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), "best_model.pth")
        print("Best model saved")

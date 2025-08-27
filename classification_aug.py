#Augmentations + test accuracy logging 

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
import torch
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from torch.nn import CrossEntropyLoss
from torch.optim import AdamW
from torch.utils.tensorboard import SummaryWriter
from sklearn.metrics import accuracy_score, classification_report
from tqdm import tqdm
from PIL import Image
from torchvision import transforms
from torchvision.transforms import RandAugment
from transformers import AutoImageProcessor, ViTForImageClassification



#Configs 
output_dir = "./vit-hba1c-checkpoints"
os.makedirs(output_dir, exist_ok=True)
log_dir = "./logs"
os.makedirs(log_dir, exist_ok=True)

num_epochs = 20
train_batch_size = 8
eval_batch_size = 8
learning_rate = 2e-4
save_total_limit = 2
img_size = 224  # ViT default input size

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#Image augmentations 
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(img_size, scale=(0.6, 1.0)),
    transforms.RandomRotation((0, 75)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(p=0.5)
    transforms.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.9, 1.1), shear=10) #affine transformations 
    transforms.RandomPerspective(distortion_scale=0.2, p=0.5) #warping/distortions 

    RandAugment(num_ops=2, magnitude=7),
    transforms.ToTensor(),
]) #maybe consider gaussian noise/ albumentations library?

val_transform = transforms.Compose([
    transforms.Resize((img_size, img_size)),
    transforms.ToTensor(),
])

#Load data
segmented_dir = "/media/16TB_Storage/aruzhan/octa_featvecs"
segmented_files = [f for f in os.listdir(segmented_dir) if f.endswith('.png')]
segmented_files_full_path = [os.path.join(segmented_dir, f) for f in segmented_files]

gly_status_path = "/media/16TB_Storage/CenteredData/dataset/gly_status.csv"
df = pd.read_csv(gly_status_path)

participants_path = "/media/16TB_Storage/CenteredData/dataset/participants.tsv"
participants_df = pd.read_csv(participants_path, sep='\t')

# Prepare dataset df
segmented_df = pd.DataFrame({
    'image_path': segmented_files_full_path,
})
segmented_df['patient_id'] = segmented_df['image_path'].apply(lambda x: int(os.path.basename(x).split('_')[1]))
segmented_df = pd.merge(segmented_df, df, left_on='patient_id', right_on='person_id', how='left')
segmented_df = pd.merge(segmented_df, participants_df[['participant_id', 'recommended_split']],
                        left_on='patient_id', right_on='participant_id', how='left')

# Classify HbA1c
def classify_hba1c(hba1c):
    if hba1c < 5.7:
        return 'Healthy'
    elif hba1c < 6.5:
        return 'Prediabetic'
    else:
        return 'Diabetic'

segmented_df['HbA1c_category'] = segmented_df['HbA1c'].apply(classify_hba1c)

# Labels
label_to_id = {label: idx for idx, label in enumerate(segmented_df['HbA1c_category'].unique())}
segmented_df['label_id'] = segmented_df['HbA1c_category'].map(label_to_id)

#Custom Dataset 
class HbA1cImageDataset(Dataset):
    def __init__(self, dataframe, processor, transform=None):
        self.df = dataframe.reset_index(drop=True)
        self.processor = processor
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = Image.open(row['image_path']).convert('RGB')
        if self.transform:
            image = self.transform(image)
        inputs = self.processor(image, return_tensors='pt')
        inputs['labels'] = torch.tensor(row['label_id'], dtype=torch.long)
        return {k: v.squeeze(0) for k, v in inputs.items()}

#Split datasets 
train_df = segmented_df[segmented_df['recommended_split'] == 'train']
val_df   = segmented_df[segmented_df['recommended_split'] == 'val']
test_df  = segmented_df[segmented_df['recommended_split'] == 'test']

train_dataset = HbA1cImageDataset(train_df, processor=AutoImageProcessor.from_pretrained("google/vit-base-patch16-224-in21k"),
                                  transform=train_transform)
val_dataset   = HbA1cImageDataset(val_df, processor=AutoImageProcessor.from_pretrained("google/vit-base-patch16-224-in21k"),
                                  transform=val_transform)
test_dataset  = HbA1cImageDataset(test_df, processor=AutoImageProcessor.from_pretrained("google/vit-base-patch16-224-in21k"),
                                  transform=val_transform)

train_loader = DataLoader(train_dataset, batch_size=train_batch_size, shuffle=True)
val_loader   = DataLoader(val_dataset, batch_size=eval_batch_size)
test_loader  = DataLoader(test_dataset, batch_size=eval_batch_size)

#model 
processor = AutoImageProcessor.from_pretrained("google/vit-base-patch16-224-in21k")
id_to_label = {v: k for k, v in label_to_id.items()}

# Force CPU first
model = ViTForImageClassification.from_pretrained(
    "google/vit-base-patch16-224-in21k",
    num_labels=len(label_to_id),
    id2label=id_to_label,
    label2id=label_to_id
)
model.to("cpu")  # load fully on CPU
torch.cuda.empty_cache()
model.to("cuda:0")  # GPU 1 is cuda:0 because of CUDA_VISIBLE_DEVICES=1
'''
model = ViTForImageClassification.from_pretrained(
    "google/vit-base-patch16-224-in21k",
    num_labels=len(label_to_id),
    id2label=id_to_label,
    label2id=label_to_id
)
'''
model.to(device)

optimizer = AdamW(model.parameters(), lr=learning_rate)
criterion = CrossEntropyLoss()
writer = SummaryWriter(log_dir=log_dir)

#Training loop 
best_val_acc = 0.0
checkpoint_paths = []

for epoch in range(num_epochs):
    print(f"\nEpoch {epoch+1}/{num_epochs}")

    #train 
    model.train()
    train_loss = 0.0
    all_preds, all_labels = [], []
    for batch in tqdm(train_loader, desc="Training"):
        optimizer.zero_grad()
        inputs = batch['pixel_values'].to(device)
        labels = batch['labels'].to(device)
        outputs = model(inputs)
        logits = outputs.logits
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        train_loss += loss.item() * inputs.size(0)
        preds = torch.argmax(logits, dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
    train_loss /= len(train_loader.dataset)
    train_acc = accuracy_score(all_labels, all_preds)
    writer.add_scalar("Loss/train", train_loss, epoch)
    writer.add_scalar("Accuracy/train", train_acc, epoch)
    print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")

    # Validation
    model.eval()
    val_loss = 0.0
    val_preds, val_labels = [], []
    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Validation"):
            inputs = batch['pixel_values'].to(device)
            labels = batch['labels'].to(device)
            outputs = model(inputs)
            logits = outputs.logits
            loss = criterion(logits, labels)

            val_loss += loss.item() * inputs.size(0)
            preds = torch.argmax(logits, dim=1)
            val_preds.extend(preds.cpu().numpy())
            val_labels.extend(labels.cpu().numpy())
    val_loss /= len(val_loader.dataset)
    val_acc = accuracy_score(val_labels, val_preds)
    writer.add_scalar("Loss/val", val_loss, epoch)
    writer.add_scalar("Accuracy/val", val_acc, epoch)
    print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

    # Save best model
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        checkpoint_path = os.path.join(output_dir, f"best_model_epoch{epoch+1}.pt")
        torch.save(model.state_dict(), checkpoint_path)
        checkpoint_paths.append(checkpoint_path)
        if len(checkpoint_paths) > save_total_limit:
            old_ckpt = checkpoint_paths.pop(0)
            os.remove(old_ckpt)
        print("Saved best model!")


#Testing 
model.load_state_dict(torch.load(checkpoint_paths[-1]))
model.eval()
test_loss = 0.0
test_preds, test_labels = [], []
with torch.no_grad():
    for batch in tqdm(test_loader, desc="Testing"):
        inputs = batch['pixel_values'].to(device)
        labels = batch['labels'].to(device)
        outputs = model(inputs)
        logits = outputs.logits
        loss = criterion(logits, labels)   # compute test loss
        test_loss += loss.item() * inputs.size(0)

        preds = torch.argmax(logits, dim=1)
        test_preds.extend(preds.cpu().numpy())
        test_labels.extend(labels.cpu().numpy())

test_loss /= len(test_loader.dataset)
test_acc = accuracy_score(test_labels, test_preds)

print(f"\nTest Loss: {test_loss:.4f}, Test Acc: {test_acc:.4f}")
print("Classification Report:")
print(classification_report(test_labels, test_preds, target_names=list(label_to_id.keys()), zero_division=0))

# Log to TensorBoard
writer.add_scalar("Loss/test", test_loss, num_epochs)      # use num_epochs so it appears after training ends
writer.add_scalar("Accuracy/test", test_acc, num_epochs)


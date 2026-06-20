import torch
from torch.utils.data import Dataset, DataLoader, random_split
import numpy as np

class SatComSpectrogramDataset(Dataset):
    def __init__(self, size=1000, img_size=64, num_classes=5, transform=None):
        self.size = size
        self.img_size = img_size
        self.num_classes = num_classes
        self.transform = transform
        

        self.data = []
        self.labels = []
        
        np.random.seed(42)
        for i in range(size):
            label = i % num_classes
       
            spectrogram = np.random.normal(0, 0.2, (img_size, img_size))
            
            if label == 1: 
                spectrogram[img_size//2, :] += 5.0
            elif label == 2: 
                spectrogram += np.random.normal(3.0, 1.0, (img_size, img_size))
            elif label == 3: 
                for x in range(img_size):
                    spectrogram[x, min(x, img_size-1)] += 4.0
            elif label == 4: 
                spectrogram[:, img_size//4] += 6.0
                spectrogram[:, 3*img_size//4] += 6.0
                
            self.data.append(spectrogram.astype(np.float32))
            self.labels.append(label)

    def __len__(self):
        return self.size

    def __getitem__(self, idx):

        x = np.expand_dims(self.data[idx], axis=0)
        y = self.labels[idx]
        
        # Превращаем в тензоры PyTorch
        x_tensor = torch.tensor(x, dtype=torch.float32)
        y_tensor = torch.tensor(y, dtype=torch.long)
        

        if self.transform:
            x_tensor = self.transform(x_tensor)
            
        return x_tensor, y_tensor


# Аугментация: добавление легкого случайного аддитивного шума
class RandomNoise(object):
    def __init__(self, mean=0., std=0.05):
        self.mean = mean
        self.std = std
        
    def __call__(self, tensor):
        return tensor + torch.randn(tensor.size()) * self.std + self.mean


# Функция подготовки пайплайнов загрузки данных (Train / Val / Test)
def get_dataloaders(config: dict):

    dataset = SatComSpectrogramDataset(
        size=1200, 
        img_size=config['training']['img_size'],
        num_classes=len(config['models']['classes'])
    )
    
    # Разбиваем в пропорции 70% / 15% / 15% (как указано в твоем плане)
    train_size = int(0.7 * len(dataset))
    val_size = int(0.15 * len(dataset))
    test_size = len(dataset) - train_size - val_size
    
    train_dataset, val_dataset, test_dataset = random_split(
        dataset, [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    # Применяем аугментацию только на обучающую выборку (для предотвращения переобучения)
    train_dataset.dataset.transform = RandomNoise()
    
    # Создаем загрузчики (Dataloaders)
    train_loader = DataLoader(train_dataset, batch_size=config['training']['batch_size'], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config['training']['batch_size'], shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=config['training']['batch_size'], shuffle=False)
    
    return train_loader, val_loader, test_loader
import torch
from torch.utils.data import Dataset
class LibriDataset(Dataset):
    def __init__(self,X,Y):
        self.data=X
        self.label=torch.LongTensor(Y) if Y is not None else None
    def __getitem__(self,index):
        if self.label is not None:
            return self.data[index],self.label[index]
        else:
            return self.data[index]
    def __len__(self):
        return len(self.data)
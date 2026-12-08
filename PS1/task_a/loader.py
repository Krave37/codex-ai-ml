import numpy as np
from torchvision import datasets, transforms as T
from torch.utils.data import Subset, DataLoader

Results_path = "/home/krave37/ml-projects/codex-ai-ml/PS1/task_a/results/"
Data_path = "/home/krave37/ml-projects/data/PetImages/"


def get_loaders(size):
    X = np.load(Results_path + "split_train.npy")
    Y = np.load(Results_path + "split_val.npy")
    Z = np.load(Results_path + "split_test.npy")

    a = [0.485, 0.456, 0.406]
    b = [0.229, 0.224, 0.225]
    train = T.Compose([T.Resize((size, size)), T.RandomHorizontalFlip(), T.ToTensor(), T.Normalize(a, b)])
    e_val = T.Compose([T.Resize((size, size)), T.ToTensor(), T.Normalize(a, b)])

    complete_training_data = datasets.ImageFolder(Data_path, transform = train)
    rest_data = datasets.ImageFolder(Data_path, transform = e_val)

    data_for_training = Subset(complete_training_data, X)
    data_for_val = Subset(rest_data, Y)
    data_for_test = Subset(rest_data, Z)

    dataloader_train = DataLoader(data_for_training, batch_size = 64, shuffle = True, num_workers = 8, pin_memory = True)
    dataloader_val = DataLoader(data_for_val, batch_size = 64, shuffle = False, num_workers = 8, pin_memory = True)
    dataloader_test = DataLoader(data_for_test, batch_size = 64, shuffle = False, num_workers = 8, pin_memory = True)

    return dataloader_train, dataloader_val, dataloader_test

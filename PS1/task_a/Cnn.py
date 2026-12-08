import torch.nn as Neu

def convolution_block(c_in,c_out):
    return Neu.Sequential(Neu.Conv2d(c_in,c_out,kernel_size=3, padding = 1), Neu.BatchNorm2d(c_out),Neu.ReLU(),Neu.MaxPool2d(2))

class Cnn(Neu.Module):
    def __init__(self):
        super().__init__()
        self.features = Neu.Sequential(convolution_block(3,32),convolution_block(32,64),convolution_block(64,128),convolution_block(128,256))
        self.pool = Neu.AdaptiveAvgPool2d(1)
        self.head = Neu.Sequential(Neu.Flatten(),Neu.Dropout(0.3),Neu.Linear(256,1))
    def forward(self,x):
        return self.head(self.pool(self.features(x)))


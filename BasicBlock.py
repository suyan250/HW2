import torch.nn as nn

class BasicBlock(nn.Module):
    def __init__(self,input_dim,output_dim):
        super(BasicBlock,self).__init__()
        self.block=nn.Sequential(
            nn.Linear(input_dim,output_dim),
            nn.ReLU(),
        )
    def forward(self,x):
        x=self.block(x)
        return x

class Classifier(nn.Module):
    def __init__(self,input_dim,output_dim=41,hidden_layers=1,hidden_dim=256):
        super(Classifier,self).__init__()
        layers = [BasicBlock(input_dim=input_dim, output_dim=hidden_dim)]
        layers.extend([BasicBlock(hidden_dim, hidden_dim) for _ in range(hidden_layers-1)])
        layers.append(nn.Linear(hidden_dim, output_dim))
        self.fc = nn.Sequential(*layers)
    def forward(self,x):
        x=self.fc(x)
        return x
# super(BasicBlock, self).__init__():super 会根据 BasicBlock 的 MRO（方法解析顺序），从 self 所属类（通常是 BasicBlock 或其子类）的 MRO 列表中，找到 BasicBlock 之后的第一个父类，然后调用该父类的 __init__ 方法。
# 例如，若 BasicBlock 的父类是 Base，则这行代码等价于调用 Base.__init__(self)（但通过 MRO 查找更灵活，尤其适合多继承）。
# 列表前的*是 Python 的解包运算符，作用是将列表中的元素 “展开” 为独立的个体，而不是作为一个整体列表使用。


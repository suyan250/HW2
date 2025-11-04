import os
from sympy.core import trailing
import torch
from tqdm import tqdm
import numpy as np
import random
from BasicBlock import BasicBlock,Classifier
from torch.utils.data import DataLoader
import gc
import torch
from torch.utils.data import Dataset
from LibriDataset import LibriDataset
def same_seeds(seed):
    random.seed(seed) 
    np.random.seed(seed)  
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed) 
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False      # 禁用CuDNN自动优化（确保确定性）
torch.backends.cudnn.deterministic = True   # 启用CuDNN确定性模式
# torch.manual_seed(seed) 用于设置 PyTorch 默认的 CPU 随机数生成器的种子值。
# 设置种子后，PyTorch 中所有基于 CPU 的随机操作（比如张量初始化、Dropout、数据打乱、模型参数初始化等）都会变得确定（即每次运行结果相同）。

def load_feat(path):
    feat=torch.load(path)
    return feat
#torch.load(f, map_location=None, pickle_module=pickle, **pickle_load_args)
# 主要作用： 将使用 torch.save() 保存的 序列化对象（如张量、模型、字典等） 从磁盘加载回内存
# f	str / file-like object	文件路径（字符串）或者一个类似文件的对象（比如用 open 打开的文件）。这个文件应该是之前通过 torch.save() 保存的。
# map_location	str / torch.device / callable	非常重要！ 用于控制加载的张量放在哪个设备上（比如 CPU 或 GPU）。如果保存时是在 GPU 上，但你现在想加载到 CPU 上，就需要用这个参数做映射。常用值有 'cpu' 或 torch.device('cpu') 。也可以是一个函数，自定义设备映射逻辑。
# pickle_module	module	用于反序列化的 pickle 模块，默认是 Python 自带的 pickle 。一般不需要改。
# **pickle_load_args	-	传递给底层的 pickle 加载函数的额外参数，一般用不到。



def shift(x,n):
    if n<0:
        left=x[0].repeat(-n,1)
        right=x[:n]#x[:-1] 是一种切片操作，用于获取序列（如列表、字符串、元组等）中 "从开头到倒数第二个元素" 的所有元素（不包含最后一个元素）。
    elif n>0:
        right=x[-1].repeat(n,1)
        left=x[n:]
    else:
        return x
    return torch.cat((left,right),dim=0)

def concat_feat(x,concat_n):
    assert concat_n % 2==1
    if concat_n<2:
        return x
    seq_len=x.shape[0]
    feature_dim=x.shape[1]
    x=x.repeat(1, concat_n)  # 在特征维度上重复concat_n次
    x=x.view(seq_len,concat_n,feature_dim).permute(1,0,2)
    mid=(concat_n//2)
    for r_idx in range(1,mid+1):
        x[mid+r_idx,:]=shift(x[mid+r_idx],r_idx)#向右平移r_idx
        x[mid-r_idx,:]=shift(x[mid-r_idx],-r_idx)#向左平移r_idx
    x=x.permute(1,0,2).view(seq_len,feature_dim*concat_n)
    return x

# assert 条件表达式, 错误提示信息（可选）
# 如果条件表达式为True：assert语句什么都不做，程序继续执行。
# 如果条件表达式为False：assert会立即抛出AssertionError异常，并附带可选的错误提示信息，程序终止（除非被try-except捕获）。

# x.repeat(*repeats)：PyTorch 张量的方法，按指定次数复制张量的每个维度。
# 参数(1, concat_n)表示：第 0 维（时间步维度）复制 1 次（不重复），第 1 维（特征维度）复制concat_n次。
# 效果：假设原始x形状为[seq_len, feature_dim]，复制后形状变为[seq_len, feature_dim * concat_n]。
# 例：x为[100, 64]，concat_n=3时，结果为[100, 64*3=192]。

# torch.cat(tensors, dim=0, out=None)：PyTorch 张量的方法，将多个张量拼接在一起，拼接的维度由dim指定。

# x.permute(*dims)：PyTorch 张量的方法，重新排列维度顺序。
# 参数(1, 0, 2)表示：将第 1 维（concat_n分支）放到第 0 维，第 0 维（seq_len时间步）放到第 1 维，第 2 维（feature_dim）不变。

def preprocess_data(split,feat_dir,phone_path,concat_nframes,train_ratio=0.8,random_seed=1213):
    class_num=41
    if split=='train' or split=='val':
        mode='train'
    elif split=='test':
        mode='test'
    else:
        raise ValueError('Invalid \'split\' argument for dataset: PhoneDataset!')
    label_dict={}
    usage_list=[]
    if mode=='train':
        for line in open(os.path.join(phone_path,f'{mode}_labels.txt')).readlines():
            line=line.strip('\n').split(' ')
            label_dict[line[0]]=[int(p) for p in line[1:]]
        usage_list= open(os.path.join(phone_path,f'train_split.txt')).readlines()
        random.seed(random_seed)
        random.shuffle(usage_list)
        train_len=int(len(usage_list)*train_ratio)
        usage_list=usage_list[:train_len] if mode=='train' else usage_list[train_len:]
    elif mode=='test':
        usage_list=open(os.path.join(phone_path,f'test_split.txt')).readlines()
    usage_list=[line.strip('\n') for line in usage_list]
    print('[Dataset] - # phone classes: ' + str(class_num) + ', number of utterances for ' + split + ': ' + str(len(usage_list)))
    max_len=3000000
    X=torch.empty(max_len,39*concat_nframes)
    if mode=='train':
        Y=torch.empty(max_len,dtype=torch.long)
    idx=0
    for i,fname in tqdm(enumerate(usage_list)):
        # 根据模式选择正确的子目录
        if mode == 'train':
            feat_path = os.path.join(feat_dir, 'train', f'{fname}.pt')
        else:  # mode == 'test'
            feat_path = os.path.join(feat_dir, 'test', f'{fname}.pt')
        feat=load_feat(feat_path)
        cur_len=len(feat)
        feat=concat_feat(feat,concat_nframes)
        X[idx:idx+cur_len,:]=feat
        if mode=='train':
            label=torch.LongTensor(label_dict[fname])
            Y[idx:idx+cur_len]=label
        idx+=cur_len
    X=X[:idx]
    if mode=='train':
        Y=Y[:idx]
    print(f'[INFO] {split} set')
    print(X.shape)
    if mode == 'train':
      print(Y.shape)
      return X, Y
    else:
      return X
# raise 语句的作用：raise 是 Python 中用于主动触发异常的关键字。当程序遇到不符合逻辑或预期的情况时，通过 raise 抛出异常，可以中断程序执行并传递错误信息，避免程序在错误状态下继续运行（可能导致更隐蔽的问题）。
# ValueError 类型：ValueError 是 Python 内置的异常类型，专门用于表示 “输入的参数值合法，但值不符合预期范围或条件” 的情况。这里的场景是：split 是一个字符串（类型合法），但不是程序允许的 'train'、'val' 或 'test'（值不合法），因此用 ValueError 最合适。
# 错误信息的意义：字符串 'Invalid \'split\' argument...' 是对错误的具体描述，明确告诉调用者：split 参数的值不合法，必须是 'train'、'val' 或 'test' 中的一个。

# line.strip('\n')：移除末尾的换行符
# strip('\n')是字符串的方法，作用是删除字符串两端的指定字符（这里指定删除\n，即换行符）。
# .split(' ')：按空格分割字符串为列表
# split(' ')是字符串的方法，作用是将字符串按照空格作为分隔符拆分成多个子字符串，返回一个列表。

# torch.empty(...)：PyTorch 中创建未初始化张量的函数。与 torch.zeros（初始化为 0）或 torch.randn（初始化为随机值）不同，torch.empty 只分配内存但不初始化值，因此创建速度更快（尤其对于大张量），适合后续会被覆盖的场景（这里后续会填充真实标签）。
# max_len：张量的长度（第一维度大小），对应预分配的最大时间步数量（3000000），确保能容纳所有训练 / 验证数据的标签（避免动态扩展内存的效率损耗）。
# dtype=torch.long：指定张量的数据类型为 “长整型”（64 位整数）。在分类任务中，标签通常是离散的类别索引（如 0~40，对应 41 个语音类别），长整型足以存储这些索引，且是 PyTorch 分类损失函数（如 CrossEntropyLoss）要求的标签数据类型（若用其他类型可能导致报错）。
#tqdm(enumerate(usage_list))：tqdm 用于显示循环进度条（方便观察处理速度）；enumerate(usage_list) 会同时返回 usage_list 中每个元素的索引（i） 和文件名（fname），usage_list 是之前筛选出的 “当前数据集（train/val/test）的语音文件名列表”。

concat_nframes = 3   # the number of frames to concat with, n must be odd (total 2k+1 = n frames)
train_ratio = 0.75   # the ratio of data used for training, the rest will be used for validation

# training parameters
seed = 1213          # random seed
batch_size = 512        # batch size
num_epoch = 10         # the number of training epoch
learning_rate = 1e-4      # learning rate
model_path = './model.ckpt'  # the path where the checkpoint will be saved

# model parameters
# TODO: change the value of "hidden_layers" or "hidden_dim" for medium baseline
input_dim = 39 * concat_nframes  # the input dim of the model, you should not change the value
hidden_layers = 2          # the number of hidden layers
hidden_dim = 64           # the hidden dim of each hidden layer

same_seeds(seed)

device='cuda' if torch.cuda.is_available() else 'cpu'
print(device)

train_X, train_y = preprocess_data(
    split='train',
    feat_dir='./libriphone/feat',
    phone_path='./libriphone',
    concat_nframes=concat_nframes,
    train_ratio=train_ratio,
    random_seed=seed
)
val_X, val_y = preprocess_data(
    split='val',
    feat_dir='./libriphone/feat',
    phone_path='./libriphone',
    concat_nframes=concat_nframes,
    train_ratio=train_ratio,
    random_seed=seed
)
train_set=LibriDataset(train_X,train_y)
val_set=LibriDataset(val_X,val_y)

del train_X,train_y,val_X,val_y
gc.collect()

train_loader=DataLoader(train_set,batch_size=batch_size,shuffle=True,num_workers=0)
val_loader=DataLoader(val_set,batch_size=batch_size,shuffle=False,num_workers=0)

model = Classifier(input_dim=input_dim, hidden_layers=hidden_layers, hidden_dim=hidden_dim).to(device)

criterion=torch.nn.CrossEntropyLoss()

optimizer=torch.optim.Adam(model.parameters(),lr=learning_rate)

best_acc=0.0

for epoch in range(num_epoch):
    train_acc=0.0
    train_loss=0.0
    val_acc=0.0
    val_loss=0.0
    model.train()
    for i,batch in enumerate(tqdm(train_loader)):
        features,labels=batch
        features=features.to(device)
        labels=labels.to(device)
        optimizer.zero_grad()
        outputs=model(features)
        loss=criterion(outputs,labels)
        loss.backward()
        optimizer.step()
        _,train_pred=torch.max(outputs,dim=1)
        train_acc+=(train_pred.detach()==labels.detach()).sum().item()
        train_loss+=loss.item()

# torch.max() 是 PyTorch 中用于计算张量最大值的函数，这里的用法是 torch.max(input, dim)，返回两个值：
# 第一个值：input 张量在 dim 维度上的最大值（按该维度压缩后的结果）；
# 第二个值：这些最大值在 dim 维度上的索引位置（即最大值对应的下标）。

    model.eval()
    with torch.no_grad():
        for i,batch in enumerate(tqdm(val_loader)):
            features,labels=batch
            features=features.to(device)
            labels=labels.to(device)
            outputs=model(features)
            loss=criterion(outputs,labels)
            _,val_pred=torch.max(outputs,dim=1)
            val_acc+=(val_pred.detach()==labels.detach()).sum().item()
            val_loss+=loss.item()
    print(f'[{epoch+1:03d}/{num_epoch:03d}] Train Acc: {train_acc/len(train_set):3.5f} Loss: {train_loss/len(train_loader):3.5f} | Val Acc: {val_acc/len(val_set):3.5f} loss: {val_loss/len(val_loader):3.5f}')

    # if the model improves, save a checkpoint at this epoch
    if val_acc > best_acc:
        best_acc = val_acc
        torch.save(model.state_dict(), model_path)
        print(f'saving model with acc {best_acc/len(val_set):.5f}')

del train_set, val_set
del train_loader, val_loader
gc.collect()


test_X = preprocess_data(split='test', feat_dir='./libriphone/feat', phone_path='./libriphone', concat_nframes=concat_nframes)
test_set = LibriDataset(test_X, None)
test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=0)
pred = np.array([], dtype=np.int32)

model.eval()
with torch.no_grad():
    for i, batch in enumerate(tqdm(test_loader)):
        features = batch
        features = features.to(device)

        outputs = model(features)

        _, test_pred = torch.max(outputs, 1) # get the index of the class with the highest probability
        pred = np.concatenate((pred, test_pred.cpu().numpy()), axis=0)
with open('prediction.csv', 'w') as f:
    f.write('Id,Class\n')
    for i, y in enumerate(pred):
        f.write('{},{}\n'.format(i, y))

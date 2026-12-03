import os
import torch
import torch.nn as nn
from torch.nn import functional as F

"""----------------超参数设定----------------"""
batch_size = 64
block_size = 256
max_iters = 5000 
eval_interval = 500
learning_rate = 3e-4
device = 'cuda' if torch.cuda.is_available() else 'cpu'
eval_iters = 200
n_embd = 384
n_head = 6
n_layer = 6
dropout = 0.2
"""-----------------准备数据------------------------"""
torch.manual_seed(1337)

here = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(here, 'input.txt'), 'r', encoding='utf-8') as f:
    text = f.read()

#读取字符
chars = sorted(list(set(text)))
vocab_size = len(chars)
#打表
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]              # encoder:编码函数
decode = lambda l: ''.join([itos[i] for i in l])     # decoder:解编码函数

#训练集和验证集划分
data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]


#取样函数
def get_batch(split):
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    x, y = x.to(device), y.to(device)
    return x, y


@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()   #评估模式，dropout关闭
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out
"""----------------构建transformer------------------------"""
"""一个注意力头"""
class Head(nn.Module):

    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)    # (B,T,C)
        q = self.query(x)  # (B,T,C)
        
        wei = q @ k.transpose(-2, -1) * C**-0.5                     # (B, T, C) @ (B, C, T) -> (B, T, T)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))  # (B, T, T)
        wei = F.softmax(wei, dim=-1)                                # (B, T, T)
        wei = self.dropout(wei)
        
        v = self.value(x)  # (B,T,C)
        out = wei @ v      # (B, T, T) @ (B, T, C) -> (B, T, C)
        return out

"""合成多头自注意力类"""
class MultiHeadAttention(nn.Module):

    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out))
        return out


"""FFN类(前馈神经网络）：一个基础的神经网络(带有随机失活层)"""
class FeedFoward(nn.Module):

    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),           # """随即关闭0.2的神经元，防止过拟合"""
        )
        """随即关闭0.2的神经元，防止过拟合"""

    def forward(self, x):
        return self.net(x)


"""block:layer归一化->多头自注意力->残差连接->layer归一化->前馈神经网络->残差连接"""
class Block(nn.Module):

    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedFoward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class GPTLanguageModel(nn.Module):

    def __init__(self):
        super().__init__()
        """token向量嵌入层"""
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd) 
        """位置向量嵌入层"""  """x = token_embedding + position_embedding"""
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        """block堆叠容器"""
        self.blocks = nn.Sequential(*[Block(n_embd, n_head=n_head) for _ in range(n_layer)]) 
        """层归一化函数"""
        self.ln_f = nn.LayerNorm(n_embd)
        """线性层函数"""
        self.lm_head = nn.Linear(n_embd, vocab_size)

        """初始化权重"""
        self.apply(self._init_weights)

    """初始化定义"""
    def _init_weights(self, module):

        """线性层初始化  与 Embedding层初始化"""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)  #weight初始化为均值为0，标准差为0.02的正态分布
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)                     #bias初始化为0
        
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)  #weight初始化为均值为0，标准差为0.02的正态分布

    def forward(self, idx, targets=None):
        B, T = idx.shape

        """embedding"""
        tok_emb = self.token_embedding_table(idx)  # (B,T,C)
        pos_emb = self.position_embedding_table(torch.arange(T, device=device))  # (T,C)
        x = tok_emb + pos_emb  # (B,T,C)
        """block"""
        x = self.blocks(x)     # (B,T,C)
        """layer归一化"""
        x = self.ln_f(x)       # (B,T,C)
        """线性层"""
        logits = self.lm_head(x)  # (B,T,vocab_size)
        """判断是在训练还是生成,返回logits和loss"""
        if targets is None:   
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B * T, C)
            targets = targets.view(B * T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss
    """生成结果函数"""
    def generate(self, idx, max_new_tokens):
        """idx是上下文,max_new_tokens是要生成的最大长度"""
        for _ in range(max_new_tokens):
            #取最近的block_size个字符作为上下文
            idx_cond = idx[:, -block_size:]
            #前向传播计算logits和loss
            logits, loss = self(idx_cond)
            #取最后一个时间的logits
            logits = logits[:, -1, :]  #(B, C)
            #分数变成概率分布
            probs = F.softmax(logits, dim=-1)  #(B, C)
            #预测下一个
            idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)
            #拼接在idx上
            idx = torch.cat((idx, idx_next), dim=1)  # (B, T+1)
        return idx


model = GPTLanguageModel()
"""将模型放到GPU上"""
m = model.to(device)
"""看看有多少参数"""
print(sum(p.numel() for p in m.parameters()) / 1e6, 'M parameters')

"""优化器"""
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate) 

"""max_iters=5000次训练,在每eval_interval=500次训练时评估一次"""
for iter in range(max_iters):

    if iter % eval_interval == 0 or iter == max_iters - 1:
        losses = estimate_loss()
        print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

    # sample a batch of data
    xb, yb = get_batch('train')

    # evaluate the loss
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    """反向传播算梯度"""
    loss.backward()       
    """用AdamW优化器更新参数"""  
    optimizer.step()

#使用这个模型
context = torch.zeros((1, 1), dtype=torch.long, device=device)
print(decode(m.generate(context, max_new_tokens=500)[0].tolist()))


"""---------------------result-----------------------"""
#PS D:\神经网络学习> & 'D:\Program_File\Python\python_kernals\python3.13\python.exe' 'd:/神经网络学习/lecture7_gpt_multihead.py'
#D:\Program_File\Python\python_kernals\python3.13\Lib\site-packages\torch\_subclasses\functional_tensor.py:307: UserWarning: Failed to initialize NumPy: No module named 'numpy' (Triggered internally at C:\actions-runner\_work\pytorch\pytorch\pytorch\torch\csrc\utils\tensor_numpy.cpp:84.)
#  cpu = _conversion_method_template(device=torch.device("cpu"))

"""
10.788929 M parameters
step 0: train loss 4.2221, val loss 4.2305
step 500: train loss 1.9497, val loss 2.0620
step 1000: train loss 1.4581, val loss 1.6525
step 1500: train loss 1.3020, val loss 1.5423
step 2000: train loss 1.2188, val loss 1.5091
step 2500: train loss 1.1506, val loss 1.4873
step 3000: train loss 1.1057, val loss 1.4752
step 3500: train loss 1.0508, val loss 1.4828
step 4000: train loss 0.9981, val loss 1.4965
step 4500: train loss 0.9503, val loss 1.5162
step 4999: train loss 0.9003, val loss 1.5407

Would I tell be the king royalty and shung
My father's laffagate: the colour'd brother
My gracious lord and might his hungry blood
Belewick order, which is strain'd, to mock yourself
Must reploted by the age,
With cuurtating of itself, whilst thou lie in pup
By using something that you body climbe
That you have a grichthy likewish breast prince,
That I spake, thicken your queen's are new,
And yet not yet not trempt these any night.

ApThosoevather:
The worthily appeared vanities,
Being your answ
"""

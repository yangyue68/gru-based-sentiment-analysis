import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import config

class ReviewModel(nn.Module):
    def __init__(self,vocab_size):
        super(ReviewModel,self).__init__()
        self.embedding = nn.Embedding(vocab_size,config.EMBEDDING_DIM)
        self.gru = nn.GRU(config.EMBEDDING_DIM,config.HIDDEN_DIM,batch_first=True)
        self.linear = nn.Linear(config.HIDDEN_DIM,1)

    def forward(self,input_tensor):
        # input_tensor.shape:[batch_size,seq_len]
        embedded = self.embedding(input_tensor)
        output, _ = self.gru(embedded)
        #output.shape:[batch_size,seq_len,hidden_size]

        #下面要获取最后一个时间步的隐藏状态作为linear层的输入
        #但是不能再用output[:,-1,:]
        #因为input_tensor都做了填充对齐到SEQ_LEN的长度，最后一个时间步不是真正的时间步
        batch_size = output.shape[0]
        last_hidden = output[torch.arange(batch_size),(input_tensor!=0).sum(dim=1)-1,:]
        return self.linear(last_hidden)
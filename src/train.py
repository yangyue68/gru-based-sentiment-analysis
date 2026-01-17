import torch
from statsmodels.base.covtype import descriptions

from tokenizer import JiebaTokenizer
import config
from model import ReviewModel
import dataset
from torch import nn
from torch.utils import tensorboard
import time
from tqdm import tqdm

def train_one_epoch(train_dataloader, model, loss_function, optimizer,epoch):
    total_loss = 0
    description="第{}轮训练中".format(epoch)
    for inputs, labels in tqdm(train_dataloader,desc=description):
        inputs, labels = inputs.to(config.DEVICE), labels.to(config.DEVICE)
        optimizer.zero_grad()
        outputs = model(inputs)
        outputs = torch.sigmoid(outputs)
        outputs=outputs.squeeze(dim=1)
        loss = loss_function(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(train_dataloader)
def train():
    #分词器
    tokenizer = JiebaTokenizer.from_vocab(config.MODELS_DIR/"vocab.txt")

    #模型
    model = ReviewModel(tokenizer.vocab_size).to(config.DEVICE)

    #数据
    train_dataloader = dataset.get_dataloader()

    #损失函数
    loss_function = nn.BCEWithLogitsLoss()

    #优化器
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)

    #日志记录器
    writer = tensorboard.SummaryWriter(config.LOGS_DIR/time.strftime("%Y%m%d-%H%M%S"))
    best_loss = float("inf")
    for epoch in range(1,1+config.EPOCH):
        print(f"=======================EPOCH {epoch}==========================")
        loss=train_one_epoch(train_dataloader,model,loss_function,optimizer,epoch)
        print(f"loss: {loss}")
        writer.add_scalar("loss",loss,epoch)
        if loss < best_loss:
            best_loss = loss
            torch.save(model.state_dict(),config.MODELS_DIR/"model.pth")


    writer.close()

if __name__ == '__main__':
    train()

import torch

from tokenizer import JiebaTokenizer
from model import ReviewModel
from dataset import get_dataloader
import config
def run_evaluate():
    #分词器
    tokenizer = JiebaTokenizer.from_vocab(config.MODELS_DIR/"vocab.txt")

    #模型
    model = ReviewModel(tokenizer.vocab_size).to(config.DEVICE)
    model.load_state_dict(torch.load(config.MODELS_DIR/"model.pth",map_location=config.DEVICE))

    #测试集
    test_dataloader = get_dataloader(train=False)

    acc_count=0
    total_count=0
    for input_text, label in test_dataloader:
        input_tensor = input_text.to(config.DEVICE)
        label = label.to(config.DEVICE)
        output = model(input_tensor)
        output=torch.sigmoid(output)
        output = output.squeeze(dim=1)
        output = output>0.5
        for o, t in zip(output, label):
            if o==t:
                acc_count+=1
            total_count+=1
    print(f"预测准确率：",acc_count/total_count)


if __name__ == '__main__':
    run_evaluate()
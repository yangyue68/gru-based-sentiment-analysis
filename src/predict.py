from tokenizer import JiebaTokenizer
from model import ReviewModel
import torch
import config


def predict(input_text, tokenizer, model):
    inut_indexs=tokenizer.encode(input_text,config.SEQ_LEN)
    input_tensor=torch.tensor([inut_indexs],dtype=torch.long).to(config.DEVICE)
    outputs=model(input_tensor)
    return torch.sigmoid(outputs).item()


def run_predict():
    #分词器
    tokenizer = JiebaTokenizer.from_vocab(config.MODELS_DIR/"vocab.txt")
    #模型
    model = ReviewModel(tokenizer.vocab_size).to(config.DEVICE)
    model.load_state_dict(torch.load(config.MODELS_DIR/"model.pth",map_location=config.DEVICE))
    model.eval()

    while True:
        print("请输入评论，输入q、quit或exit退出")
        input_text=input(">")
        if input_text in ["exit","quit","q"]:
            print("感谢使用，欢迎下次再来")
            break
        if input_text.strip()=="":
            continue

        result=predict(input_text,tokenizer,model)

        if(result>0.5):
            print("正向评论，置信度为：",result)
        else:
            print("负向评论，置信度为：", 1-result)


if __name__ == '__main__':
    run_predict()
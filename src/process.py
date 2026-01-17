from tokenizer import JiebaTokenizer
from sklearn.model_selection import train_test_split
import config
import pandas as pd
def process():
    #读取原始数据
    df = pd.read_csv(config.RAW_DIR/"online_shopping_10_cats.csv",usecols=["label","review"]).dropna().sample(1000)

    #划分数据集
    train_df,test_df = train_test_split(df,test_size=0.2,random_state=42)

    #生成词表
    JiebaTokenizer.build_vocab(train_df["review"].tolist(),config.MODELS_DIR/"vocab.txt")

    #分词器
    tokenizer = JiebaTokenizer.from_vocab(config.MODELS_DIR/"vocab.txt")

    #生成训练集
    train_df["review"] = train_df["review"].apply(lambda x:tokenizer.encode(x,config.SEQ_LEN))

    #保存训练集
    train_df.to_json(config.PROCESSED_DIR/"train.jsonl",orient="records",lines=True)

    #生成测试集
    test_df["review"] = test_df["review"].apply(lambda x:tokenizer.encode(x,config.SEQ_LEN))

    #保存测试集
    test_df.to_json(config.PROCESSED_DIR/"test.jsonl",orient="records",lines=True)




if __name__ == '__main__':
    process()

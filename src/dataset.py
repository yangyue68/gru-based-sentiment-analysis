from torch.utils.data import Dataset,DataLoader
import pandas as pd
import torch
import config
class ReviewDataset(Dataset):
    def __init__(self,file_path):
        self.data=pd.read_json(file_path,lines=True,orient='records').to_dict('records')

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        input_tensor = torch.tensor(self.data[idx]['review'],dtype=torch.long)
        target_tensor = torch.tensor(self.data[idx]['label'],dtype=torch.float)#虽然生成的训练集和测试集里面label是0或1,像个整数
        #但是label会参与到nn.BCEWithLogitsLoss函数中计算，而这个函数的两个参数要求形状一致、都为float类型
        return input_tensor,target_tensor

def get_dataloader(train=True):
    file_path = config.PROCESSED_DIR/"train.jsonl" if train else config.PROCESSED_DIR/"test.jsonl"
    return DataLoader(ReviewDataset(file_path),batch_size=config.BATCH_SIZE,shuffle=train,num_workers=config.NUM_WORKERS)


if __name__ == '__main__':
    train_dataloader = get_dataloader()
    test_dataloader = get_dataloader(train=False)
    print(len(train_dataloader))
    print(len(test_dataloader))
    for input_tensor,target_tensor in train_dataloader:
        print(input_tensor.shape)
        print(target_tensor.shape)
        break

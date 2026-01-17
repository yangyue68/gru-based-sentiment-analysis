import logging

import jieba
import torch
jieba.setLogLevel(logging.WARNING)

class JiebaTokenizer:
    pad_token="<pad>"
    unk_token="<unk>"

    def __init__(self,vocab_list):
        self.vocab_list = vocab_list
        self.vocab_size = len(self.vocab_list)
        self.index2word={index:word for index,word in enumerate(self.vocab_list)}
        self.word2index={word:index for index,word in enumerate(self.vocab_list)}
        self.pad_token_index=self.word2index[self.pad_token]
        self.unk_token_index=self.word2index[self.unk_token]

    @classmethod
    def tokenize(cls, text):
        return jieba.lcut(text)

    @classmethod
    def build_vocab(cls,sentences,vocab_file):
        vocab_set = set()
        for sentence in sentences:
            tokens = cls.tokenize(sentence)
            for token in tokens:
                if token.strip()!="":
                    vocab_set.add(token)
        vocab_list = [cls.pad_token,cls.unk_token]+list(vocab_set)
        with open(vocab_file,'w',encoding='utf-8') as f:
            for word in vocab_list:
                f.write(word+'\n')

    @classmethod
    def from_vocab(cls,vocab_file):
        with open(vocab_file,'r',encoding='utf-8') as f:
            vocab_list=[line.strip() for line in f.readlines()]
        return cls(vocab_list)

    def encode(self,sentence,seq_len):
        tokens = self.tokenize(sentence)
        if len(tokens)>seq_len:
            tokens = tokens[:seq_len]
        elif len(tokens)<seq_len:
            tokens = tokens + [self.pad_token]*(seq_len-len(tokens))

        return [self.word2index.get(token,self.unk_token_index) for token in tokens]


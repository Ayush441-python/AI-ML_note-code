import pandas as pd

import torch
from torch.nn import nn
from torch.optim import optim

import nltk
import re

from nltk.tokenize import sent_tokenize

from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer
ss = SnowballStemmer('english')




df = pd.read_csv("data/imdb_master.csv",encoding="latin1")

ss = sent_tokenize()
y=[]

for i in range(0,len(df)):
    x = re.sub('[^a-zA-Z]',' ',df[i])
    x = x.lower()
    x = x.split()
    x = [ss.stem(word) for word in x if not word in stopwords.words('english')]
    x = ' '.join(x)
    y.append(x)




print("everything is fine")


class RNN(nn.Module):
    def __int__(self):
        super().__init__()

    self.model = nn.Sequential(
        nn.RNN()
    )
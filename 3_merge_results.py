import pickle
import pandas as pd
import os
from collections import Counter
from natsort import natsorted

path = r'/home/adam/PycharmProjects/SSIM_ML/data/'
filelist = natsorted([f for f in os.listdir(path) if '.pkl' in f])
sample_name = 'borderline'

plt_dict = {'fname': [], 'class': [], 'confidence': []}

for f in filelist:
    with open(path + f, 'rb') as f:
        dict = pickle.load(f)

    first_column = list(dict.keys())
    print(first_column)

    plt_dict['fname'].extend(dict['fname'])

    plt_dict['class'].extend(dict['class'])

    plt_dict['confidence'].extend(dict['confidence'])

    classification = dict['class']
    print(Counter(classification).keys()) # equals to list(set(words))
    print(Counter(classification).values()) # counts the elements' frequency

    name = path + sample_name
    results = pd.DataFrame.from_dict(plt_dict)
    results.to_csv(name + '.csv', sep=',', index=False, encoding='utf-8')
import pickle
import os
from natsort import natsorted

path = r'/home/adam/PycharmProjects/SSIM_ML/data/done/borderline/'
filelist = natsorted([f for f in os.listdir(path) if '.pkl' in f])

plt_dict = {'fname': [], 'class': [], 'confidence': []}

for f in filelist:
    with open(path + f, 'rb') as f:
        dict = pickle.load(f)

    for fname, cls, conf in zip(dict['fname'], dict['class'], dict['confidence']):
        if cls == 'ring':
            print(fname)
            # try:
            #     name = fname.split('_')[0] + '_diffSTED_KO' + fname.split('KO')[1]
            # except IndexError:
            #     name = fname.split('_')[0] + '_diffSTED_ko' + fname.split('ko')[1]
            name = fname.split('STED')[0] + 'diffSTED' + fname.split('STED')[1]
            print(name)
            plt_dict['fname'].append(name)
            plt_dict['class'].append(cls)
            plt_dict['confidence'].append(conf)

with open('borderlinewithring.pkl', 'wb') as f:
    pickle.dump(plt_dict, f)

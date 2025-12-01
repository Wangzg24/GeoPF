import math
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.transforms as transforms
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.decomposition import KernelPCA
from sklearn.preprocessing import MinMaxScaler, MaxAbsScaler, RobustScaler, StandardScaler
from scipy.stats import gaussian_kde
import random
import argparse
import os
import json
from matplotlib.gridspec import GridSpec
import itertools







def read_data(name):
    with open(name) as f:
        data = json.load(f)
    return data

if __name__ == '__main__':

    # our
    gclp_3 = 'gclp_3.json'
    gclp_5 = 'gclp_5.json'
    gclp_7 = 'gclp_7.json'
    gclp_9 = 'gclp_9.json'


    add_3 = 'addition_3.json'
    add_5 = 'addition_5.json'
    add_7 = 'addition_7.json'
    add_9 = 'addition_9.json'

    simplefsrc_9 = 'simplefsrc_9.json'
    bert_9 = 'proto_bert_9.json'

    gclp_3 = read_data(gclp_3)
    gclp_5 = read_data(gclp_5)
    gclp_7 = read_data(gclp_7)
    gclp_9 = read_data(gclp_9)

    add_3 = read_data(add_3)
    add_5 = read_data(add_5)
    add_7 = read_data(add_7)
    add_9 = read_data(add_9)

    simplefsrc_9 = read_data(simplefsrc_9)
    bert_9 = read_data(bert_9)

    seed = 1234
    np.random.seed(seed)
    random.seed(seed)

    kpca = KernelPCA(n_components=2, kernel='rbf', gamma=0.1)

    res_gclp_3 = kpca.fit_transform(gclp_3)  # [NQ, 2]
    res_gclp_5 = kpca.fit_transform(gclp_5)  # [NQ, 2]
    res_gclp_7 = kpca.fit_transform(gclp_7)  # [NQ, 2]
    res_gclp_9 = kpca.fit_transform(gclp_9)  # [NQ, 2]

    res_add_3 = kpca.fit_transform(add_3)  # [NQ, 2]
    res_add_5 = kpca.fit_transform(add_5)  # [NQ, 2]
    res_add_7 = kpca.fit_transform(add_7)  # [NQ, 2]
    res_add_9 = kpca.fit_transform(add_9)  # [NQ, 2]
    res_simplefsrc_9 = kpca.fit_transform(simplefsrc_9)  # [NQ, 2]
    res_bert_9 = kpca.fit_transform(bert_9)  # [NQ, 2]

    ax1 = plt.subplot(aspect='equal')
    res = res_gclp_9
    name = 'res_gclp_9'
    p1 = ax1.scatter(res[0][0], res[0][1], c='#000000', s=50, marker='.')
    p2 = ax1.scatter(res[1][0], res[1][1], c='#FF0000', s=50, marker='.')
    p3 = ax1.scatter(res[2][0], res[2][1], c='#FF7F50', s=50, marker='.')
    p4 = ax1.scatter(res[3][0], res[3][1], c='#0000FF', s=50, marker='.')
    p5 = ax1.scatter(res[4][0], res[4][1], c='#FF00FF', s=50, marker='.')
    p6 = ax1.scatter(res[5][0], res[5][1], c='#808080', s=50, marker='.')
    p7 = ax1.scatter(res[6][0], res[6][1], c='#FFA500', s=50, marker='.')
    p8 = ax1.scatter(res[7][0], res[7][1], c='#800080', s=50, marker='.')
    p9 = ax1.scatter(res[8][0], res[8][1], c='#A52A2A', s=50, marker='.')

    plt.xlim(-1, 1)
    plt.ylim(-1, 1)
    
    plt.savefig(name + str(seed) + '.png')
    plt.show()
    # Clear the contents of the current graphic
    plt.clf()
    print('finish!')

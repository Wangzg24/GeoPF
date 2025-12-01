import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics.pairwise import cosine_similarity
import json
from sklearn.preprocessing import MinMaxScaler, MaxAbsScaler, RobustScaler, StandardScaler

def read_json(name):
    with open(name) as f:
        data = json.load(f)
    return data

name_gclp_3 = 'gclp_3.json'
name_gclp_5 = 'gclp_5.json'
name_gclp_7 = 'gclp_7.json'
name_gclp_9 = 'gclp_9.json'

name_add_3 = 'addition_3.json'
name_add_5 = 'addition_5.json'
name_add_7 = 'addition_7.json'
name_add_9 = 'addition_9.json'

gclp_3 = read_json(name_gclp_3)
gclp_5 = read_json(name_gclp_5)
gclp_7 = read_json(name_gclp_7)
gclp_9 = read_json(name_gclp_9)

add_3 = read_json(name_add_3)
add_5 = read_json(name_add_5)
add_7 = read_json(name_add_7)
add_9 = read_json(name_add_9)

use_data = gclp_9
use_data_name = 'gclp_9'

# Calculate the cosine similarity to obtain an N x N similarity matrix.
similarity_matrix = cosine_similarity(use_data)
mean = round(np.mean(similarity_matrix), 3)
print(mean)

# Set the style of Seaborn
sns.set(style="white")
plt.rcParams['font.family'] = 'Times New Roman'
# Customize Cubehelix mappings with sharp contrast.
cmap = sns.cubehelix_palette(
    start=1.5, 
    rot=1, 
    gamma=0.3, 
    hue=1.5, 
    dark=0.2, 
    light=0.95,
    as_cmap=True
)

xname = 'Addition'
sns.heatmap(similarity_matrix, cmap=cmap, vmin=0.8, vmax=1)
plt.xlabel(xname+'(AVE='+str(mean)+')', fontsize=15)
plt.savefig(use_data_name + '.png')
plt.show()
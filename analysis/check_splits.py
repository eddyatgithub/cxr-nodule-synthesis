"""Compare det_data/ built by make_det_data.py and make_test_set.py with the tables of the paper (splits/, annotations/)."""
import os
import pandas as pd

os.chdir(os.environ.get('NODULE_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
m = pd.read_csv('det_data/node21/images.csv').merge(pd.read_csv('splits/node21_split.csv'), on='image', how='outer', suffixes=('', '_paper'))
print(f'NODE21 split: {(m.split == m.split_paper).sum()} of {len(m)} images agree')
b = pd.read_csv('det_data/node21/boxes.csv'); b['nodule'] = b.groupby('image').cumcount() + 1
m = b.merge(pd.read_csv('splits/node21_nodule_zones.csv'), on=['image', 'nodule'], how='outer', suffixes=('', '_paper'))
print(f'NODE21 zones: {(m.zone == m.zone_paper).sum()} of {len(m)} nodules agree')
b = pd.read_csv('det_data/nihdet/boxes.csv'); b['nodule'] = b.groupby('image').cumcount() + 1; b['image'] += '.png'
m = b.merge(pd.read_csv('annotations/nih_det_boxes.csv'), on=['image', 'nodule'], how='outer', suffixes=('', '_paper'))
print(f'NIH-Det zones: {(m.zone == m.zone_paper).sum()} of {len(m)} nodules agree')

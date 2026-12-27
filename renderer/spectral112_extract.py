"""Extract one signed linear channel from a spectral112 contribution cube."""
import argparse
import json
from pathlib import Path
import numpy as np

p = argparse.ArgumentParser()
p.add_argument('--view', type=Path, default=Path(__file__).resolve().parent / 'output112-spectral-view')
p.add_argument('--source', choices=['all', 'sodium', 'led', 'environment'], required=True)
p.add_argument('--stage', choices=['direct', 'single', 'multi', 'all'], required=True)
p.add_argument('--channel', required=True)
p.add_argument('--output', type=Path, required=True, help='output .npy file')
a = p.parse_args()
bands = json.loads((Path(__file__).resolve().parent / 'output110-spectral-fhd' / 'spectral-bands.json').read_text())
if a.channel not in bands['channels']:
    p.error('unknown channel; choose one of: ' + ', '.join(bands['channels']))
cube = np.load(a.view / f'{a.source}__{a.stage}.npy', mmap_mode='r')
np.save(a.output, np.asarray(cube[:, :, bands['channels'].index(a.channel)]))

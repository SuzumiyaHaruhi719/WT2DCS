"""Run with the verify executable and adapter index, no game files needed."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np


def panel(folder):
    uv = np.array([[[0, 0], [1, 0], [1, 1]], [[0, 0], [1, 1], [0, 1]]], np.float32)
    for m in ('d', 'w'):
        uv.tofile(folder / (m + 'uv'))
        np.pad(uv, ((0, 0), (0, 0), (0, 1))).tofile(folder / (m + 'p'))
        np.zeros(2, 'u4').tofile(folder / (m + 'part'))
        np.zeros(2, 'u2').tofile(folder / (m + 'mat'))
    uv.tofile(folder / 'duv1')
    np.zeros(2, 'u1').tofile(folder / 'dhid')
    paint = np.full((128, 128, 3), [95, 135, 165], 'u1')
    paint.tofile(folder / 'wt')
    paint.tofile(folder / 'base')
    paint[48:80, 24:48] = [245, 225, 45]
    paint.tofile(folder / 'decal')
    alpha = np.zeros((128, 128), 'u1')
    alpha[42:86, 18:54] = 255
    alpha.tofile(folder / 'alpha')
    mesh = dict(mats=['livery'], parts=['panel'])
    pics = [[[k, 128, 128], ['livery']] for k in ['base', 'decal']]
    scene = dict(wt=mesh, dcs=mesh, paints=[[['wt', 128, 128], 0]],
                 pics=pics, stocks=[None, None], blank=[])
    (folder / 'scene.json').write_text(json.dumps(scene))


def run(folder, card):
    subprocess.run([sys.argv[1], str(folder), card], check=True)
    q, = json.loads((folder / 'results.json').read_text())
    assert q['take'] and q['texture'] == 1
    return q['before']


with tempfile.TemporaryDirectory(dir='.') as tmp:
    path = Path(tmp)
    panel(path)
    cpu = run(path, 'cpu')
    gpu = run(path, sys.argv[2])
    assert abs(cpu - gpu) < .001, (cpu, gpu)

"""
NSD, verifica veloce (senza rileggere i beta) dopo preproc/build_nsd_data.py:
  1) ordine delle colonne fMRI: la ricostruzione ha i vertici giusti ma in ordine di ncsnr crescente;
     si prova a riordinarli per indice di vertice dentro ogni emisfero (scelta con maschera booleana)
     e si confronta con la demo;
  2) definizione di shared_all_indexes (50 righe nella demo, 66 con "test shared visti da tutti").

Uso (dalla cartella del repository, ambiente b2b_nvtf):
    python preproc/check_nsd_column_order.py [--subj 1]
"""
import argparse
import glob
import os

import numpy as np
import scipy.io
import torch

TAG = '_fsaverage_betas_fithrf_GLMdenoise_RR'
TPS = 750
N_HEMI = 163842


def tl(p):
    x = torch.load(p, map_location='cpu')
    return x.numpy() if torch.is_tensor(x) else np.asarray(x)


def report(name, x, y):
    d = np.abs(x.astype(np.float64) - y.astype(np.float64))
    print('  %-44s diff max %.2e  diff media %.2e  colonne esatte (<1e-4) %d'
          % (name, d.max(), d.mean(), int((d.max(0) < 1e-4).sum())), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--subj', type=int, default=1)
    ap.add_argument('--nsd-dir', default='/scratch_share/islab/glauco.rinaldi/datasets/NSD')
    ap.add_argument('--mine', default='/scratch_share/islab/glauco.rinaldi/processed/NSD')
    ap.add_argument('--demo', default='/scratch_share/islab/glauco.rinaldi/demo_data/Processed_data/NSD')
    a = ap.parse_args()
    s = a.subj
    fn = 'FMRI_ordered_10k_subj0%d%s.pt' % (s, TAG)

    mine = tl(os.path.join(a.mine, fn)); demo = tl(os.path.join(a.demo, fn))
    v = np.load(os.path.join(a.mine, 'vertices_subj0%d.npy' % s))      # vertice di ogni mia colonna
    print('1) Ordine delle colonne (%s vs demo %s):' % (mine.shape, demo.shape), flush=True)
    report('come costruito (ncsnr crescente)', mine, demo)
    # per indice di vertice dentro ogni emisfero (lh prima di rh: gli indici rh sono gia' spostati)
    order = np.argsort(v, kind='stable')
    report('riordinato per indice di vertice', mine[:, order], demo)
    # per ncsnr decrescente
    report('ordine inverso (ncsnr decrescente)', np.concatenate([mine[:, :5000][:, ::-1], mine[:, 5000:][:, ::-1]], 1), demo)

    # 2) shared_all_indexes
    print('\n2) shared_all_indexes:', flush=True)
    sai_demo = tl(os.path.join(a.demo, 'shared_all_indexes_subj0%d.pt' % s)).ravel()
    exp = scipy.io.loadmat(glob.glob(os.path.join(a.nsd_dir, '**', 'nsd_expdesign.mat'), recursive=True)[0])
    subjectim = exp['subjectim'].astype(np.int64); master = exp['masterordering'].ravel().astype(np.int64) - 1
    labels = tl(os.path.join(a.mine, 'Images_ordered_10k_labels_subj0%d%s.pt' % (s, TAG))).ravel().astype(int)
    tms = tl(os.path.join(a.demo, 'test_mask_shared.pt')) > 0
    print('  demo: %d righe; righe di test shared del soggetto: %d' % (len(sai_demo), int(tms[labels].sum())), flush=True)
    full = {1: 40, 2: 40, 3: 32, 4: 30, 5: 40, 6: 32, 7: 40, 8: 30}

    def rows_for(sess, min_reps, subjects=range(1, 9)):
        ok = np.ones(1000, bool)
        for k in subjects:
            reps = np.bincount(master[:sess[k] * TPS], minlength=10000)[:1000]
            ok &= reps >= min_reps
        ids = subjectim[0, :1000][ok]
        return np.nonzero(np.isin(labels, ids) & tms[labels])[0]

    variants = {}
    for name, sess in [('sessioni autori (tot-3)', {k: n - 3 for k, n in full.items()}),
                       ('tutte le sessioni', full),
                       ('27 sessioni per tutti', {k: 27 for k in full})]:
        for min_reps in (1, 2, 3):
            variants['%s, >=%d rip.' % (name, min_reps)] = rows_for(sess, min_reps)
    for name, r in variants.items():
        same = len(r) == len(sai_demo) and np.array_equal(r, sai_demo)
        print('  %-40s %3d righe %s' % (name, len(r), '<- IDENTICO' if same else
              '(in comune con la demo: %d)' % len(np.intersect1d(r, sai_demo))), flush=True)


if __name__ == '__main__':
    main()

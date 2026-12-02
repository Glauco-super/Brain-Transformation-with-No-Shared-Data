"""
Fase C (Fig. 4) - dati per la MAPPATURA ANATOMICA tra soggetti NSD (linea ciano della Fig. 4a).

Il repository degli autori non contiene il codice della mappatura anatomica: il notebook carica solo il
risultato (transf_anatomical_NSD_fsaverage_corr_calc_mat.npy). Con i dati in fsaverage la mappatura
anatomica e' naturale: tutti i soggetti sono nello stesso spazio di vertici, quindi la "predizione" della
fMRI del soggetto target j a partire dal soggetto sorgente i e' semplicemente la fMRI di i negli STESSI
vertici fsaverage scelti per j.

Il problema e' che ogni soggetto ha i suoi 10000 vertici (top-5000 per emisfero per ncsnr): nei file
preprocessati di i non ci sono i vertici di j. Questo script ricalcola quindi, per un soggetto, la fMRI
con ESATTAMENTE la stessa pipeline di preproc/build_nsd_data.py (z-score per sessione con ddof=1, media
sulle ripetizioni, stessa gestione dei NaN) ma sull'UNIONE dei vertici scelti per tutti gli 8 soggetti
(vertices_subj0k.npy scritti da build_nsd_data.py), e solo per le immagini SHARED (le uniche su cui si
valutano le trasformazioni).

Uscita: <out-dir>/fmri_shared_union_subj0N.npz con
    fmri      (righe shared, vertici dell'unione) float32
    labels    id NSD (base 1) delle righe, nello stesso ordine dei file preprocessati
    vertices  indici fsaverage dell'unione (lh 0..163841, rh +163842), ordinati
Controllo incluso: sui vertici del soggetto stesso il risultato deve coincidere con
FMRI_ordered_10k_subj0N_... (righe shared).

Uso (dalla cartella del repository, ambiente b2b_nvtf):
    python preproc/build_nsd_anatomical.py --subj N
"""
import argparse
import glob
import os
import sys
import time

import numpy as np
import nibabel as nib
import scipy.io
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_nsd_data import find, seen_positions, N_SESS_AUTHORS, TPS, TAG


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--subj', type=int, required=True)
    ap.add_argument('--nsd-dir', default='/scratch_share/islab/glauco.rinaldi/datasets/NSD')
    ap.add_argument('--proc-dir', default='/scratch_share/islab/glauco.rinaldi/processed/NSD',
                    help='cartella con vertices_subj0k.npy e i file preprocessati')
    ap.add_argument('--out-dir', default='/scratch_share/islab/glauco.rinaldi/processed/NSD/anatomical')
    ap.add_argument('--n-sess', type=int, default=None, help='predefinito: sessioni disponibili agli autori')
    a = ap.parse_args()
    s = a.subj
    n_sess = a.n_sess or N_SESS_AUTHORS[s]
    os.makedirs(a.out_dir, exist_ok=True)
    t0 = time.time()

    # --- unione dei vertici scelti per gli 8 soggetti
    vert = {k: np.load(os.path.join(a.proc_dir, 'vertices_subj0%d.npy' % k)) for k in range(1, 9)}
    union = np.unique(np.concatenate(list(vert.values())))
    print('soggetto %d, sessioni 1-%d | vertici nell\'unione degli 8 soggetti: %d' % (s, n_sess, len(union)), flush=True)

    # --- righe: come build_nsd_data, ma solo le shared (posizione < 1000)
    exp = scipy.io.loadmat(find(a.nsd_dir, 'nsd_expdesign.mat'))
    subjectim = exp['subjectim'].astype(np.int64)
    master = exp['masterordering'].ravel().astype(np.int64) - 1
    pos = seen_positions(master, n_sess)
    pos_sh = pos[pos < 1000]
    labels = subjectim[s - 1, pos_sh]
    print('righe shared: %d' % len(pos_sh), flush=True)

    beta_dir = [os.path.dirname(h) for h in glob.glob(os.path.join(a.nsd_dir, '**', 'lh.betas_session01.mgh'), recursive=True)
                if 'subj%02d' % s in h and 'fsaverage' in h and 'betas_fithrf_GLMdenoise_RR' in h][0]

    pos2row = -np.ones(10000, np.int64); pos2row[pos_sh] = np.arange(len(pos_sh))
    acc = np.zeros((len(pos_sh), len(union)), np.float64)
    cnt_el = np.zeros((len(pos_sh), len(union)), np.int16)
    for sess in range(1, n_sess + 1):
        parts = []
        for hemi in ('lh', 'rh'):
            img = nib.load(os.path.join(beta_dir, '%s.betas_session%02d.mgh' % (hemi, sess)))
            parts.append(np.asarray(img.dataobj, np.float32).reshape(img.shape[0], -1).T)
        x = np.concatenate(parts, axis=1)[:, union].astype(np.float64)      # 750 x |unione|
        sd = x.std(0, ddof=1)
        bad = ~np.isfinite(x).all(0) | ~(sd > 0)
        z = (x - x.mean(0)) / np.where(bad, 1, sd)          # z-score sui 750 trial della sessione
        z[:, bad] = np.nan
        valid = np.isfinite(z)
        r = pos2row[master[(sess - 1) * TPS: sess * TPS]]
        keep = r >= 0                                       # solo i trial con immagini shared
        np.add.at(acc, r[keep], np.where(valid[keep], z[keep], 0))
        np.add.at(cnt_el, r[keep], valid[keep].astype(np.int16))
        if sess % 5 == 0 or sess == n_sess:
            print('  sessione %d/%d (%.0f s)' % (sess, n_sess, time.time() - t0), flush=True)
    fmri = np.where(cnt_el == 0, 0, acc / np.maximum(cnt_el, 1)).astype(np.float32)
    print('fMRI %s, valori senza ripetizioni valide (posti a 0): %d' % (fmri.shape, int((cnt_el == 0).sum())), flush=True)

    # --- controllo: sui vertici del soggetto deve coincidere con il file preprocessato
    own = torch.load(os.path.join(a.proc_dir, 'FMRI_ordered_10k_subj0%d%s.pt' % (s, TAG))).numpy()
    own_lab = torch.load(os.path.join(a.proc_dir, 'Images_ordered_10k_labels_subj0%d%s.pt' % (s, TAG))).numpy().ravel().astype(np.int64)
    rows_own = np.nonzero(np.isin(own_lab, labels))[0]
    assert np.array_equal(own_lab[rows_own], labels), 'ordine delle righe shared diverso dal file preprocessato'
    cols = np.searchsorted(union, vert[s])
    d = np.abs(fmri[:, cols].astype(np.float64) - own[rows_own].astype(np.float64))
    print('CONTROLLO vs FMRI_ordered_10k (righe shared, vertici propri): diff max %.2e, diff media %.2e'
          % (d.max(), d.mean()), flush=True)

    out = os.path.join(a.out_dir, 'fmri_shared_union_subj0%d.npz' % s)
    np.savez(out, fmri=fmri, labels=labels, vertices=union)
    print('salvato %s (%.0f s)' % (out, time.time() - t0), flush=True)


if __name__ == '__main__':
    main()

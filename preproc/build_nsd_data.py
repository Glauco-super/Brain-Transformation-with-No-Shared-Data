"""
Costruisce i file NSD preprocessati che il codice si aspetta (data/Processed_data/NSD/) a partire
dai dati NSD scaricati, con la pipeline ricavata dal confronto con la demo di subj01
(preproc/check_nsd_rows_images.py, check_nsd_fmri.py, check_nsd_fmri2.py):

  righe     immagini di subjectim (nsd_expdesign.mat) viste almeno una volta nelle sessioni
            disponibili agli autori (sessioni NSD del soggetto meno le ultime 3, trattenute da NSD
            all'epoca: subj01 -> 1-37), nell'ordine di subjectim (prima i 1000 shared);
  label     subjectim[soggetto, posizione]: id NSD in base 1;
  immagini  nsd_stimuli.hdf5 -> Utils.image_functions.image_prepare(img, 112), salvate in uint8;
  vertici   per ogni emisfero i 5000 vertici fsaverage con ncsnr piu' alto (file ?h.ncsnr.mgh di NSD),
            in ordine di INDICE di vertice (come una selezione con maschera booleana); prima lh, poi rh
            (verificato con preproc/check_nsd_column_order.py: 10000 colonne esatte, diff max 4.8e-7);
  fMRI      per ogni sessione, z-score di ogni vertice sui 750 trial (deviazione standard con ddof=1,
            come torch.std), poi media sulle ripetizioni di ogni immagine. Vertici con NaN o costanti in
            una sessione: quella sessione e' esclusa dalla loro media (aggiunta nostra, serve per subj08;
            con dati completi il risultato non cambia).

Le divisioni train/val/test (train_mask.pt, ... ) non sono dati ma il protocollo degli autori
(una divisione dei 73000 id, uguale per tutti i soggetti): con --split-dir vengono copiate da li'.

Uso (dalla cartella del repository, ambiente b2b_nvtf):
    python preproc/build_nsd_data.py --subj 1 [--out-dir ...] [--n-sess N] [--compare <cartella demo>]
"""
import argparse
import glob
import os
import shutil
import sys
import time

import numpy as np
import h5py
import nibabel as nib
import scipy.io
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
from Utils.image_functions import image_prepare

TAG = '_fsaverage_betas_fithrf_GLMdenoise_RR'
TPS = 750
N_VERT_HEMI = 5000
# Sessioni NSD completate da ogni soggetto, meno le ultime 3 (trattenute da NSD fino al 2023)
N_SESS_AUTHORS = {1: 37, 2: 37, 3: 29, 4: 27, 5: 37, 6: 29, 7: 37, 8: 27}
SPLIT_FILES = ['train_mask.pt', 'val_mask.pt', 'test_mask.pt',
               'train_mask_shared.pt', 'val_mask_shared.pt', 'test_mask_shared.pt']


def find(root, name):
    hits = sorted(glob.glob(os.path.join(root, '**', name), recursive=True))
    if not hits:
        raise SystemExit('non trovato %s sotto %s' % (name, root))
    return hits[0]


def seen_positions(master, n_sess):
    """Posizioni 0..9999 in subjectim viste almeno una volta nelle prime n_sess sessioni."""
    return np.unique(master[:n_sess * TPS])


def build(a):
    s = a.subj
    n_sess = a.n_sess or N_SESS_AUTHORS[s]
    TAG = '_%s_betas_fithrf_GLMdenoise_RR' % a.space     # nomi dei file: fsaverage o func1pt8mm (spazio nativo)
    out = a.out_dir.rstrip('/') + '/'
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    print('soggetto %d, sessioni 1-%d, uscita %s' % (s, n_sess, out), flush=True)

    exp = scipy.io.loadmat(find(a.nsd_dir, 'nsd_expdesign.mat'))
    subjectim = exp['subjectim'].astype(np.int64)                  # 8 x 10000, id in base 1
    master = exp['masterordering'].ravel().astype(np.int64) - 1    # 30000, posizioni in base 0

    # --- righe, label, maschere per riga
    pos = seen_positions(master, n_sess)
    labels = subjectim[s - 1, pos]
    print('righe: %d immagini' % len(pos), flush=True)
    torch.save(torch.tensor(labels, dtype=torch.float32).reshape(-1, 1),
               out + 'Images_ordered_10k_labels_subj0%d%s.pt' % (s, TAG))
    torch.save(torch.tensor(pos, dtype=torch.int64), out + 'iculding_ind_mask_ordered_10k_subj0%d%s.pt' % (s, TAG))
    torch.save(torch.tensor((pos < 1000).astype(np.float32)).reshape(-1, 1),
               out + 'shared_mask_ordered_10k_subj0%d%s.pt' % (s, TAG))
    # per trial (30000): il trial mostra un'immagine shared?
    torch.save(np.array([str(b) for b in (master < 1000)]), out + 'shared_mask_subj0%d.pt' % s)

    # --- immagini
    imgs = np.zeros((len(labels), 112, 112, 3), np.uint8)
    with h5py.File(find(a.nsd_dir, 'nsd_stimuli.hdf5'), 'r') as f:
        brick = f['imgBrick']
        for i, lab in enumerate(labels):
            imgs[i] = np.round(image_prepare(brick[lab - 1], 112) * 255).astype(np.uint8)
            if (i + 1) % 2000 == 0:
                print('  immagini %d/%d (%.0f s)' % (i + 1, len(labels), time.time() - t0), flush=True)
    torch.save(torch.from_numpy(imgs), out + 'Images_ordered_10k_subj0%d%s.pt' % (s, TAG))
    del imgs

    if a.space == 'func1pt8mm':
        cols, beta_dir = select_native_voxels(a, s)
    else:
        cols, beta_dir = select_fsaverage_vertices(a, s)

    # --- fMRI: z-score per sessione (ddof=1) sulle colonne scelte, media sulle ripetizioni
    fmri = average_fmri(a, s, n_sess, pos, master, beta_dir, cols, t0)
    torch.save(torch.from_numpy(fmri), out + 'FMRI_ordered_10k_subj0%d%s.pt' % (s, TAG))
    if a.space == 'func1pt8mm':
        np.save(out + 'voxels_subj0%d.npy' % s, cols)     # indici dei voxel nel volume 1,8 mm appiattito (ordine C)
    else:
        np.save(out + 'vertices_subj0%d.npy' % s, cols)   # indici fsaverage (lh 0..163841, rh +163842)
    _finish(a, s, out, labels, subjectim, master, t0)


def select_fsaverage_vertices(a, s):
    """Vertici fsaverage: top-5000 per emisfero per ncsnr di NSD (o quelli di --vertices-file), ordine crescente."""
    beta_dir = [os.path.dirname(h) for h in glob.glob(os.path.join(a.nsd_dir, '**', 'lh.betas_session01.mgh'), recursive=True)
                if 'subj%02d' % s in h and 'fsaverage' in h and 'betas_fithrf_GLMdenoise_RR' in h][0]
    cols = []
    offset = 0
    for hemi in ('lh', 'rh'):
        nc = np.asarray(nib.load(os.path.join(beta_dir, '%s.ncsnr.mgh' % hemi)).dataobj, np.float32).ravel()
        n_nan = int(np.isnan(nc).sum())
        nc = np.where(np.isnan(nc), -np.inf, nc)
        sel = np.sort(np.argsort(nc)[-N_VERT_HEMI:])          # i 5000 migliori, in ordine di indice
        print('%s: %d vertici, ncsnr NaN %d, soglia top-%d %.4f' % (hemi, len(nc), n_nan, N_VERT_HEMI, nc[sel].min()), flush=True)
        cols.append(sel + offset)
        offset += len(nc)
    cols = np.concatenate(cols)
    # --vertices-file: usa un insieme di vertici fissato invece dei migliori del soggetto. Gli autori hanno
    # usato per TUTTI i soggetti i 10.000 vertici scelti con l'ncsnr di subj01 (verificato il 09/12/2026 con
    # analysis/fig4_vertexset_check.py: con i vertici di s1 la mappatura anatomica e le ridge 200/700
    # condivise riproducono 0,197 / 0,372 / 0,415 del paper). Per riprodurre: --vertices-file vertices_subj01.npy
    if a.vertices_file:
        own = cols
        cols = np.load(a.vertices_file).astype(np.int64)
        print('vertici da %s: %d (in comune con i migliori del soggetto: %d)'
              % (a.vertices_file, len(cols), len(np.intersect1d(own, cols))), flush=True)
    return cols, beta_dir


def select_native_voxels(a, s):
    """Spazio nativo del soggetto (volume func1pt8mm): i n_vox voxel con ncsnr piu' alto in tutto il volume
    (paper, sez. 2.3: "top 10,000 voxels for NSD ... chosen from the entire brain"), in ordine di indice del
    volume appiattito in ordine C (lo stesso usato per i beta). Con --ncsnr-thresh si tengono invece tutti i
    voxel con ncsnr sopra la soglia (variante; nel codice degli autori c'e' NCSNR_tresh = 0.4)."""
    beta_dir = [os.path.dirname(h) for h in glob.glob(os.path.join(a.nsd_dir, '**', 'betas_session01.nii.gz'), recursive=True)
                if 'subj%02d' % s in h and 'func1pt8mm' in h and 'betas_fithrf_GLMdenoise_RR' in h][0]
    nc_img = nib.load(os.path.join(beta_dir, 'ncsnr.nii.gz'))
    nc = np.asarray(nc_img.dataobj, np.float32).reshape(-1)
    n_nan = int(np.isnan(nc).sum())
    nc = np.where(np.isfinite(nc), nc, -np.inf)
    if a.ncsnr_thresh is not None:
        cols = np.nonzero(nc > a.ncsnr_thresh)[0]
        print('spazio nativo %s: %d voxel, ncsnr NaN %d, voxel con ncsnr > %.2f: %d'
              % (nc_img.shape, len(nc), n_nan, a.ncsnr_thresh, len(cols)), flush=True)
    else:
        cols = np.sort(np.argsort(nc)[-a.n_vox:])
        print('spazio nativo %s: %d voxel, ncsnr NaN %d, top-%d con soglia ncsnr %.4f'
              % (nc_img.shape, len(nc), n_nan, a.n_vox, nc[cols].min()), flush=True)
    return cols, beta_dir


def load_session(a, beta_dir, sess, cols):
    """Beta di una sessione sulle colonne scelte: matrice 750 x len(cols), float64."""
    if a.space == 'func1pt8mm':
        img = nib.load(os.path.join(beta_dir, 'betas_session%02d.nii.gz' % sess))
        vol = np.asarray(img.dataobj)                               # X x Y x Z x 750, int16 (scala x300)
        return vol.reshape(-1, vol.shape[-1])[cols].T.astype(np.float64)
    parts = []
    for hemi in ('lh', 'rh'):
        img = nib.load(os.path.join(beta_dir, '%s.betas_session%02d.mgh' % (hemi, sess)))
        parts.append(np.asarray(img.dataobj, np.float32).reshape(img.shape[0], -1).T)
    return np.concatenate(parts, axis=1)[:, cols].astype(np.float64)


def average_fmri(a, s, n_sess, pos, master, beta_dir, cols, t0):
    """z-score per sessione (ddof=1) di ogni colonna sui 750 trial, poi media sulle ripetizioni di ogni immagine."""
    pos2row = -np.ones(10000, np.int64); pos2row[pos] = np.arange(len(pos))
    # Valori mancanti: in alcune sessioni di alcuni soggetti un vertice puo' avere NaN (voxel non
    # validi, vedi knowndataproblems.txt di NSD) o essere costante (deviazione standard 0). In quella
    # sessione il suo z-score non e' definito: quei trial vengono esclusi dalla media del vertice
    # (media sulle sole ripetizioni valide). Se un'immagine non ha nessuna ripetizione valida per un
    # vertice, il valore e' posto a 0 (la media dello z-score). Senza valori mancanti (es. subj01)
    # il risultato e' identico alla media semplice.
    acc = np.zeros((len(pos), len(cols)), np.float64)
    cnt_el = np.zeros((len(pos), len(cols)), np.int16)     # ripetizioni valide per riga e vertice
    cnt = np.zeros(len(pos), np.int64)                     # ripetizioni per riga
    bad_pairs = 0
    for sess in range(1, n_sess + 1):
        x = load_session(a, beta_dir, sess, cols)                       # 750 x colonne
        sd = x.std(0, ddof=1)
        bad = ~np.isfinite(x).all(0) | ~(sd > 0)                            # vertici non validi in questa sessione
        if bad.any():
            bad_pairs += int(bad.sum())
            print('  sessione %d: %d vertici scelti con NaN o costanti (esclusi in questa sessione)'
                  % (sess, int(bad.sum())), flush=True)
        z = (x - x.mean(0)) / np.where(bad, 1, sd)
        z[:, bad] = np.nan
        valid = np.isfinite(z)
        r = pos2row[master[(sess - 1) * TPS: sess * TPS]]
        np.add.at(acc, r, np.where(valid, z, 0))
        np.add.at(cnt_el, r, valid.astype(np.int16))
        np.add.at(cnt, r, 1)
        if sess % 5 == 0 or sess == n_sess:
            print('  sessione %d/%d (%.0f s)' % (sess, n_sess, time.time() - t0), flush=True)
    empty = cnt_el == 0
    fmri = np.where(empty, 0, acc / np.maximum(cnt_el, 1)).astype(np.float32)
    print('ripetizioni per immagine: min %d max %d | coppie (sessione, vertice) escluse: %d | '
          'valori medi su meno ripetizioni del solito: %d | valori senza ripetizioni valide (posti a 0): %d'
          % (cnt.min(), cnt.max(), bad_pairs, int((cnt_el < cnt[:, None]).sum()), int(empty.sum())), flush=True)
    print('fMRI %s, NaN %d' % (fmri.shape, int(np.isnan(fmri).sum())), flush=True)
    return fmri


def _finish(a, s, out, labels, subjectim, master, t0):
    # --- shared_mask (73000): id shared, dagli shared di subjectim (uguali per tutti i soggetti)
    sm = np.zeros(73000, bool); sm[subjectim[0, :1000] - 1] = True
    torch.save(sm, out + 'shared_mask.pt')

    # --- shared_all_indexes: le prime 50 righe di test shared viste da tutti gli 8 soggetti (sessioni
    #     degli autori). Per subj01 l'insieme completo ha 66 righe, che contengono tutte le 50 della demo:
    #     gli autori ne hanno tenute 50 (preproc/check_nsd_column_order.py). File non usato in addestramento.
    if a.split_dir:
        for fn in SPLIT_FILES:
            shutil.copy(os.path.join(a.split_dir, fn), out + fn)
        print('divisioni train/val/test copiate da', a.split_dir, flush=True)
        tms = np.asarray(torch.load(out + 'test_mask_shared.pt')) > 0
        seen_all = set(range(1000))
        for k in range(1, 9):
            p = seen_positions(master, N_SESS_AUTHORS[k])
            seen_all &= set(p[p < 1000].tolist())
        ids_all = subjectim[0, sorted(seen_all)]                     # id visti da tutti
        rows_all = np.nonzero(np.isin(labels, ids_all) & tms[labels])[0]
        print('righe di test shared viste da tutti: %d -> tenute le prime 50' % len(rows_all), flush=True)
        rows_all = rows_all[:50]
        torch.save(rows_all.astype(np.int64), out + 'shared_all_indexes_subj0%d.pt' % s)
        print('shared_all_indexes: %d righe' % len(rows_all), flush=True)
    print('fatto in %.0f s' % (time.time() - t0), flush=True)


def tl(p):
    x = torch.load(p, map_location='cpu')
    return x.numpy() if torch.is_tensor(x) else np.asarray(x)


def compare(a):
    s = a.subj
    names = ['FMRI_ordered_10k_subj0%d%s.pt', 'Images_ordered_10k_subj0%d%s.pt', 'Images_ordered_10k_labels_subj0%d%s.pt',
             'iculding_ind_mask_ordered_10k_subj0%d%s.pt', 'shared_mask_ordered_10k_subj0%d%s.pt']
    tag = '_%s_betas_fithrf_GLMdenoise_RR' % a.space
    names = [n % (s, tag) for n in names] + ['shared_mask_subj0%d.pt' % s, 'shared_all_indexes_subj0%d.pt' % s,
                                             'shared_mask.pt'] + SPLIT_FILES
    print('\nConfronto con', a.compare, flush=True)
    for n in names:
        p1, p2 = os.path.join(a.out_dir, n), os.path.join(a.compare, n)
        if not (os.path.exists(p1) and os.path.exists(p2)):
            print('  %-62s manca' % n); continue
        x, y = tl(p1), tl(p2)
        if x.shape != y.shape:
            print('  %-62s FORME DIVERSE %s vs %s' % (n, x.shape, y.shape)); continue
        if x.dtype.kind in 'fc':
            d = np.abs(x.astype(np.float64) - y.astype(np.float64))
            print('  %-62s %s  diff max %.2e  diff media %.2e' % (n, 'IDENTICO' if d.max() == 0 else '        ', d.max(), d.mean()))
        else:
            eq = np.array_equal(x, y)
            print('  %-62s %s' % (n, 'IDENTICO' if eq else 'DIVERSO in %d posizioni' % int((x != y).sum())))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--subj', type=int, default=1)
    ap.add_argument('--nsd-dir', default='/scratch_share/islab/glauco.rinaldi/datasets/NSD')
    ap.add_argument('--out-dir', default='/scratch_share/islab/glauco.rinaldi/processed/NSD')
    ap.add_argument('--n-sess', type=int, default=None, help='predefinito: sessioni disponibili agli autori')
    ap.add_argument('--vertices-file', default=None,
                    help='file .npy con gli indici fsaverage da usare per tutti (es. vertices_subj01.npy); '
                         'predefinito: i 5000 migliori per emisfero del soggetto')
    ap.add_argument('--space', default='fsaverage', choices=['fsaverage', 'func1pt8mm'],
                    help='fsaverage (predefinito) o func1pt8mm = spazio nativo del soggetto (volume 1,8 mm)')
    ap.add_argument('--n-vox', type=int, default=10000, help='spazio nativo: numero di voxel per ncsnr')
    ap.add_argument('--ncsnr-thresh', type=float, default=None,
                    help='spazio nativo: tutti i voxel con ncsnr sopra la soglia invece dei top --n-vox')
    ap.add_argument('--split-dir', default='/scratch_share/islab/glauco.rinaldi/demo_data/Processed_data/NSD',
                    help='cartella da cui copiare le divisioni train/val/test (protocollo degli autori)')
    ap.add_argument('--compare', default=None, help='cartella della demo da confrontare (solo subj01)')
    ap.add_argument('--compare-only', action='store_true')
    a = ap.parse_args()
    if not a.compare_only:
        build(a)
    if a.compare:
        compare(a)


if __name__ == '__main__':
    main()

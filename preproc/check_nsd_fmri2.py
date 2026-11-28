"""
NSD, terzo passo: analisi fine delle colonne fMRI della demo (dopo preproc/check_nsd_fmri.py).

Il primo passo ha mostrato che la normalizzazione e' (quasi certamente) A = z-score per vertice
dentro ogni sessione, poi media sulle ripetizioni, ma con due complicazioni:
  - "gemelli": nei dati fsaverage di NSD molti vertici vicini hanno valori identici (ricampionamento
    dalla superficie del soggetto), quindi una colonna puo' coincidere con piu' vertici;
  - NaN in alcuni vertici/sessioni.
Qui per ogni colonna si trovano TUTTI i vertici equivalenti (corr >= soglia), si misura se i valori
coincidono davvero, e si verificano le ipotesi su scelta (5000 per emisfero?) e ordine delle colonne.

Varianti di A per i NaN:  A_nan = statistiche che ignorano i NaN (nanmean/nanstd);
                           A_zero = NaN sostituiti da 0 prima dello z-score.

Uso (dalla cartella del repository, ambiente b2b_nvtf; CPU ~32 GB, ~30 min):
    python preproc/check_nsd_fmri2.py [--subj 1] [--n-rows 500]
"""
import argparse
import glob
import os
import time

import numpy as np
import nibabel as nib
import scipy.io
import torch

TAG = '_fsaverage_betas_fithrf_GLMdenoise_RR'
TPS = 750
N_SESS = 37
TWIN_R = 0.99999      # correlazione oltre cui due serie sono considerate la stessa


def tload(path):
    x = torch.load(path, map_location='cpu')
    return x.numpy() if torch.is_tensor(x) else np.asarray(x)


def load_session(beta_dir, sess):
    parts = []
    for hemi in ('lh', 'rh'):
        img = nib.load(os.path.join(beta_dir, '%s.betas_session%02d.mgh' % (hemi, sess)))
        parts.append(np.asarray(img.dataobj, dtype=np.float32).reshape(img.shape[0], -1).T)
    return np.concatenate(parts, axis=1)                     # 750 x V


def colnorm(x):
    x = np.nan_to_num(x - np.nanmean(x, 0, keepdims=True))
    n = np.linalg.norm(x, axis=0, keepdims=True); n[n == 0] = 1
    return x / n


def summary(name, d):
    print('  %-28s colonne %5d | diff max: mediana %.2e, 95%% %.2e, max %.2e | esatte (<1e-4): %d'
          % (name, d.shape[0], np.median(d), np.percentile(d, 95), d.max(), int((d < 1e-4).sum())), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--subj', type=int, default=1)
    ap.add_argument('--nsd-dir', default='/scratch_share/islab/glauco.rinaldi/datasets/NSD')
    ap.add_argument('--demo-dir', default='/scratch_share/islab/glauco.rinaldi/demo_data/Processed_data/NSD')
    ap.add_argument('--n-rows', type=int, default=500)
    ap.add_argument('--out', default='/scratch_share/islab/glauco.rinaldi/processed/NSD/check_nsd_fmri2_subj01.npz')
    a = ap.parse_args()
    s = a.subj; t0 = time.time()

    D = a.demo_dir + '/'
    fmri_demo = tload(D + 'FMRI_ordered_10k_subj0%d%s.pt' % (s, TAG))
    inc = tload(D + 'iculding_ind_mask_ordered_10k_subj0%d%s.pt' % (s, TAG)).ravel().astype(np.int64)
    exp = scipy.io.loadmat(glob.glob(os.path.join(a.nsd_dir, '**', 'nsd_expdesign.mat'), recursive=True)[0])
    master = exp['masterordering'].ravel().astype(np.int64) - 1
    beta_dir = [os.path.dirname(h) for h in glob.glob(os.path.join(a.nsd_dir, '**', 'lh.betas_session01.mgh'), recursive=True)
                if 'subj%02d' % s in h and 'fsaverage' in h and 'betas_fithrf_GLMdenoise_RR' in h][0]
    print('cartella beta:', beta_dir, flush=True)

    rows = np.linspace(0, len(inc) - 1, a.n_rows).astype(int)
    pos2row = {p: j for j, p in enumerate(inc[rows])}
    nv = None
    print('\n0) NaN nei beta e lettura delle sessioni 1-%d...' % N_SESS, flush=True)
    for sess in range(1, N_SESS + 1):
        x = load_session(beta_dir, sess)
        if nv is None:
            nv = x.shape[1]
            s_nan = np.zeros((len(rows), nv)); s_zero = np.zeros((len(rows), nv)); c_nan = np.zeros((len(rows), nv), np.int16)
            cnt = np.zeros(len(rows)); nan_sess = np.zeros(nv, np.int16)
        isn = np.isnan(x)
        nan_sess += isn.any(0)
        mu = np.nanmean(x, 0); sd = np.nanstd(x, 0); sd[~(sd > 0)] = 1; mu = np.nan_to_num(mu)
        x0 = np.where(isn, 0, x); mu0 = x0.mean(0); sd0 = x0.std(0); sd0[sd0 == 0] = 1
        for k in range(TPS):
            j = pos2row.get(master[(sess - 1) * TPS + k])
            if j is None:
                continue
            z = (x[k] - mu) / sd
            ok = ~np.isnan(z)
            s_nan[j, ok] += z[ok]; c_nan[j, ok] += 1
            s_zero[j] += (x0[k] - mu0) / sd0
            cnt[j] += 1
        if sess % 5 == 0 or sess == 1:
            print('  sessione %2d: vertici con NaN in questa sessione %d (%.0f s)' % (sess, int(isn.any(0).sum()), time.time() - t0), flush=True)
        del x, x0, isn
    print('  vertici con NaN in almeno una sessione: %d | in tutte le 37: %d'
          % (int((nan_sess > 0).sum()), int((nan_sess == N_SESS).sum())), flush=True)
    A_nan = np.where(c_nan > 0, s_nan / np.maximum(c_nan, 1), np.nan).astype(np.float32)
    A_zero = (s_zero / cnt[:, None]).astype(np.float32)
    del s_nan, s_zero

    dm = fmri_demo[rows].astype(np.float32)
    dz = colnorm(dm)
    # Colonne della demo identiche tra loro (stessa serie su tutte le 9841 righe)?
    _, first_idx, counts = np.unique(fmri_demo.T, axis=0, return_index=True, return_counts=True)
    print('\ncolonne della demo distinte: %d su %d (gruppi di colonne identiche: %d)'
          % (len(first_idx), fmri_demo.shape[1], int((counts > 1).sum())), flush=True)
    res = {}
    for name, A in [('A_nan', A_nan), ('A_zero', A_zero)]:
        print('\n1) Vertici equivalenti per ogni colonna, variante %s:' % name, flush=True)
        az = colnorm(A)
        best = np.full(dz.shape[1], -1); best_r = np.full(dz.shape[1], -2.0, np.float32)
        n_tw = np.zeros(dz.shape[1], np.int32); tw_min = np.full(dz.shape[1], nv); tw_max = np.full(dz.shape[1], -1)
        for v0 in range(0, nv, 20000):
            c = dz.T @ az[:, v0:v0 + 20000]
            top = c.argmax(1); tr = c[np.arange(len(top)), top]
            upd = tr > best_r; best[upd] = v0 + top[upd]; best_r[upd] = tr[upd]
            tw = c >= TWIN_R
            n_tw += tw.sum(1)
            has = tw.any(1)
            first = np.where(has, tw.argmax(1) + v0, nv); last = np.where(has, tw.shape[1] - 1 - tw[:, ::-1].argmax(1) + v0, -1)
            tw_min = np.minimum(tw_min, first); tw_max = np.maximum(tw_max, last)
        print('  corr migliore: min %.4f, 1%% %.4f, mediana %.6f | colonne con almeno un vertice equivalente: %d'
              % (best_r.min(), np.percentile(best_r, 1), np.median(best_r), int((n_tw > 0).sum())), flush=True)
        print('  vertici equivalenti per colonna: mediana %d, max %d | stesso emisfero per tutti? %s'
              % (np.median(n_tw[n_tw > 0]), n_tw.max(), bool(np.all((tw_min[n_tw > 0] < nv // 2) == (tw_max[n_tw > 0] < nv // 2)))), flush=True)
        diff = np.nanmax(np.abs(A[:, best] - dm), axis=0)
        summary('valori sul vertice migliore', diff)
        summary('  solo colonne con corr<0.9999', diff[best_r < 0.9999]) if (best_r < 0.9999).any() else None
        res[name] = dict(best=best, best_r=best_r, n_tw=n_tw, tw_min=tw_min, tw_max=tw_max, diff=diff)

    # Variante migliore = piu' colonne esatte
    name = max(res, key=lambda k: (res[k]['diff'] < 1e-4).sum())
    r = res[name]; best = r['best']; tw_min = r['tw_min']
    print('\n2) Struttura delle colonne (variante %s):' % name, flush=True)
    lh = best < nv // 2
    print('  colonne in lh: %d | prime 5000 colonne tutte in lh? %s | ultime 5000 tutte in rh? %s'
          % (int(lh.sum()), bool(lh[:5000].all()), bool((~lh[5000:]).all())), flush=True)
    # dove cambia emisfero lungo le colonne
    changes = np.nonzero(np.diff(lh.astype(int)))[0]
    print('  cambi di emisfero lungo le colonne: %d (primi: %s)' % (len(changes), changes[:10]), flush=True)
    for hname, m in [('lh', lh), ('rh', ~lh)]:
        idx = tw_min[m]
        print('  %s: indice minimo dei gemelli crescente lungo le colonne? %s (coppie decrescenti: %d)'
              % (hname, bool(np.all(np.diff(idx) > 0)), int((np.diff(idx) < 0).sum())), flush=True)

    # 3) Scelta con l'ncsnr di NSD: per emisfero?
    nc_files = [os.path.join(beta_dir, '%s.ncsnr.mgh' % h) for h in ('lh', 'rh')]
    if all(os.path.exists(f) for f in nc_files):
        nc = np.concatenate([np.asarray(nib.load(f).dataobj, np.float32).ravel() for f in nc_files])
        print('\n3) Scelta con l\'ncsnr di NSD (i gemelli hanno lo stesso ncsnr):', flush=True)
        for hname, sl, m in [('lh', slice(0, nv // 2), lh), ('rh', slice(nv // 2, nv), ~lh)]:
            h = np.nan_to_num(nc[sl], nan=-1)
            k = int(m.sum()); thr = np.sort(h)[::-1][k - 1]
            col_nc = nc[best[m]]
            print('  %s: %d colonne | ncsnr minimo delle colonne %.4f | soglia del top-%d dell\'emisfero %.4f | '
                  'colonne sotto la soglia: %d | ordinate per ncsnr decrescente? %s'
                  % (hname, k, col_nc.min(), k, thr, int((col_nc < thr - 1e-6).sum()),
                     bool(np.all(np.diff(col_nc) <= 1e-6))), flush=True)
        print('  NCSNR_tresh del codice = 0.4: vertici con ncsnr > 0.4: lh %d, rh %d'
              % (int((nc[:nv // 2] > 0.4).sum()), int((nc[nv // 2:] > 0.4).sum())), flush=True)

    np.savez(a.out, rows=rows, variant=name, **{k + '_' + name: v for k, v in r.items()})
    print('\nsalvato', a.out, '| tempo totale %.0f s' % (time.time() - t0), flush=True)


if __name__ == '__main__':
    main()

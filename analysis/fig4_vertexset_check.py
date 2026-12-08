"""
Fase C - ipotesi: gli autori hanno usato lo STESSO insieme di vertici fsaverage per tutti i soggetti?

Osservazione (Fig. 4b, 56 coppie): il nostro scarto dal paper dipende soprattutto dal soggetto TARGET:
+0,02 quando il target e' s1 (i cui dati sono identici alla demo degli autori), fino a +0,15 per s8.
Se gli autori avessero scelto i 10.000 vertici una volta sola (es. quelli di s1) e li avessero usati per
tutti, i soggetti 2-8 avrebbero vertici meno "buoni" per loro -> correlazioni piu' basse, soprattutto come
target, mentre s1 resterebbe uguale. Inoltre con lo stesso insieme di vertici la mappatura anatomica in
fsaverage e' una semplice corrispondenza colonna per colonna (la piu' naturale per il loro file).

Questo script usa i file di preproc/build_nsd_anatomical.py (fMRI delle immagini condivise sull'unione dei
vertici degli 8 soggetti, stessa pipeline) e, per due scelte di vertici, calcola su tutte le 56 coppie:
  - la mappatura anatomica (fMRI del sorgente negli stessi vertici del target);
  - due riferimenti senza il modello degli autori: ridge lineare sorgente -> target con 200 e 700 condivise
    di training (le prime in ordine di label, come S200/S700), alpha scelto sulle condivise di validazione.
Scelte di vertici:
  own   i vertici del TARGET (come i nostri dati preprocessati: e' quello che abbiamo usato finora)
  s1    i vertici di s1 per tutti i soggetti (ipotesi)
Metrica: correlazione di Pearson per vertice sulle immagini condivise di test comuni, media sui vertici
(come test_model_and_print). Riferimenti degli autori: anatomica M=0,197; S200 ~0,372; S700 ~0,415.

Uso (dalla cartella del repository, ambiente b2b_nvtf, solo CPU):
    python analysis/fig4_vertexset_check.py
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from Utils.params.param_NSD_load import save_dir

SUBJ = list(range(1, 9))


def corr_mean(x, y):
    xm = x - x.mean(0); ym = y - y.mean(0)
    with np.errstate(invalid='ignore', divide='ignore'):
        r = (xm * ym).sum(0) / np.sqrt((xm ** 2).sum(0) * (ym ** 2).sum(0))
    return float(np.nan_to_num(r).mean())


def ridge_pred(Xtr, Ytr, Xte, alpha):
    mx, my = Xtr.mean(0), Ytr.mean(0)
    Xc, Yc = Xtr - mx, Ytr - my
    K = Xc @ Xc.T
    A = np.linalg.solve(K + alpha * np.trace(K) / len(K) * np.eye(len(K)), Yc)
    return (Xte - mx) @ Xc.T @ A + my


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--nsd-dir', default=save_dir)
    ap.add_argument('--anat-dir', default=None)
    a = ap.parse_args()
    d = os.path.join(a.nsd_dir, '')
    ad = a.anat_dir or d + 'anatomical'
    tr_m, va_m, te_m = (np.asarray(torch.load(d + f)) > 0 for f in
                        ('train_mask_shared.pt', 'val_mask_shared.pt', 'test_mask_shared.pt'))
    U = {}
    for s in SUBJ:
        z = np.load(os.path.join(ad, 'fmri_shared_union_subj0%d.npz' % s))
        U[s] = (z['fmri'].astype(np.float64), z['labels'].astype(int), z['vertices'])
        assert np.all(np.diff(U[s][1]) > 0), 'label non ordinate per s%d' % s   # serve a searchsorted
    union = U[1][2]
    vert = {s: np.load(d + 'vertices_subj0%d.npy' % s) for s in SUBJ}
    cols = {s: np.searchsorted(union, vert[s]) for s in SUBJ}
    print('vertici in comune con s1 (su 10000): ' + ' '.join('s%d %d' % (s, len(np.intersect1d(vert[1], vert[s])))
                                                           for s in SUBJ[1:]), flush=True)

    res = {}
    for name in ('own', 's1'):
        anat, r200, r700 = np.full((8, 8), np.nan), np.full((8, 8), np.nan), np.full((8, 8), np.nan)
        for i in SUBJ:
            for j in SUBJ:
                if i == j:
                    continue
                c = cols[j] if name == 'own' else cols[1]
                Fi, Li, _ = U[i]; Fj, Lj, _ = U[j]
                common = np.intersect1d(Li, Lj)
                def rows(lmask):
                    lab = common[lmask[common]]                      # label ordinate
                    return lab, np.searchsorted(Li, lab), np.searchsorted(Lj, lab)
                _, te_i, te_j = rows(te_m)
                _, tr_i, tr_j = rows(tr_m)
                _, va_i, va_j = rows(va_m)
                Xte, Yte = Fi[te_i][:, c], Fj[te_j][:, c]
                anat[i - 1, j - 1] = corr_mean(Xte, Yte)
                for n, out in ((200, r200), (700, r700)):
                    Xtr, Ytr = Fi[tr_i[:n]][:, c], Fj[tr_j[:n]][:, c]
                    Xva, Yva = Fi[va_i][:, c], Fj[va_j][:, c]
                    best = max((corr_mean(ridge_pred(Xtr, Ytr, Xva, al), Yva), al) for al in (0.1, 1, 10))
                    out[i - 1, j - 1] = corr_mean(ridge_pred(Xtr, Ytr, Xte, best[1]), Yte)
            print('  %s: sorgente %d fatto' % (name, i), flush=True)
        res[name] = (anat, r200, r700)

    print('\n== Medie sulle 56 coppie ==   (autori: anatomica 0,197 | S200 ~0,372 | S700 ~0,415)')
    for name, (an, r2, r7) in res.items():
        print('  vertici %-4s anatomica %.4f (SD %.4f) | ridge 200 cond. %.4f | ridge 700 cond. %.4f'
              % (name, np.nanmean(an), np.nanstd(an, ddof=1), np.nanmean(r2), np.nanmean(r7)))
    print('\n== Media per TARGET (colonne) ==')
    print('  %-22s ' % '' + ' '.join('  t%d  ' % s for s in SUBJ))
    for name, (an, r2, r7) in res.items():
        for lab, m in (('anatomica', an), ('ridge 700', r7)):
            print('  %-22s ' % (name + ' ' + lab) + ' '.join('%.3f ' % v for v in np.nanmean(m, axis=0)))
    out = os.path.join(ad, 'vertexset_check.npz')
    np.savez(out, **{'%s_%s' % (n, k): m for n, ms in res.items() for k, m in zip(('anat', 'r200', 'r700'), ms)})
    print('\nsalvato', out)


if __name__ == '__main__':
    main()

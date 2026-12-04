"""
Fase C - controllo dei DATI usati dalle trasformazioni NSD -> NSD (Fig. 4), per una coppia.

Replica, senza TensorFlow, quello che fa load_data_and_encoders (Utils/train_utils.py) per
train_transformation.py con due soggetti NSD e stampa:
  1. quante righe/immagini ha ogni soggetto e come si dividono in train/val/test (divisione globale
     degli autori) e in condivise/non condivise;
  2. per ogni condizione della Fig. 4 (S200, S700, NS<N>) quali e quanti esempi entrano nell'addestramento
     della trasformazione e degli encoder, compreso il soggetto 2 non tagliato quando exp_s = 0;
  3. i controlli di "fuga" (leakage): nessuna immagine di test deve comparire in un insieme di training;
  4. l'allineamento delle immagini di test tra i due soggetti (stesse immagini, stesso ordine);
  5. due riferimenti INDIPENDENTI dal modello degli autori, sulla stessa metrica (correlazione di Pearson
     per vertice sulle immagini di test, media sui vertici, NaN -> 0 come test_model_and_print):
       - regressione ridge lineare s1 -> s2 addestrata sulle 200 / 700 coppie condivise di training
         (alpha scelto sulle condivise di validazione), cioe' la stessa informazione di S200 / S700;
     Se la ridge sulle 200 condivise da' gia' ~0,6, i valori alti vengono dai dati e non dal modello.

Uso (dalla cartella del repository, ambiente b2b_nvtf, basta la CPU):
    python analysis/check_fig4_data.py --s1 1 --s2 2
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from Utils.NSD_load_utils import Split_data_new
from Utils.params.param_NSD_load import save_dir, func_type, processing_type

NS = [200, 700, 1600, 3200, 6400]


def load_subject(s, d):
    tag = '_' + func_type + '_' + processing_type
    fmri = torch.load(d + 'FMRI_ordered_10k_subj0%d%s.pt' % (s, tag))
    keep = (fmri.std(0) != 0).numpy()                  # come ind_out in Load_NSD_data
    lab = torch.transpose(torch.load(d + 'Images_ordered_10k_labels_subj0%d%s.pt' % (s, tag)), 0, 1).numpy()[0]
    return fmri.numpy()[:, keep].astype(np.float64), lab.astype(int), int((~keep).sum())


def corr_cols(x, y):
    xm = x - x.mean(0); ym = y - y.mean(0)
    with np.errstate(invalid='ignore', divide='ignore'):
        r = (xm * ym).sum(0) / np.sqrt((xm ** 2).sum(0) * (ym ** 2).sum(0))
    return np.nan_to_num(r)


def ridge_dual(Xtr, Ytr, Xte, alpha):
    """Ridge in forma duale (n_train << n_vertici): Yhat = Xte Xtr^T (Xtr Xtr^T + a I)^-1 Ytr."""
    mx, my = Xtr.mean(0), Ytr.mean(0)
    Xc, Yc = Xtr - mx, Ytr - my
    K = Xc @ Xc.T
    A = np.linalg.solve(K + alpha * np.trace(K) / len(K) * np.eye(len(K)), Yc)
    return (Xte - mx) @ Xc.T @ A + my


def overlap(name, a, b):
    n = len(np.intersect1d(a, b))
    print('   %-62s %5d %s' % (name, n, 'OK' if n == 0 else '<-- FUGA!'))
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--s1', type=int, default=1)
    ap.add_argument('--s2', type=int, default=2)
    ap.add_argument('--nsd-dir', default=save_dir)
    a = ap.parse_args()
    d = os.path.join(a.nsd_dir, '')
    masks = {n: np.asarray(torch.load(d + n + '.pt')) for n in
             ('train_mask', 'val_mask', 'test_mask', 'train_mask_shared', 'val_mask_shared', 'test_mask_shared')}
    shared_ids = np.nonzero(np.asarray(torch.load(d + 'shared_mask.pt')))[0] + 1   # id in base 1

    F, L = {}, {}
    print('== 1. Dati per soggetto (cartella %s) ==' % d)
    for s in (a.s1, a.s2):
        F[s], L[s], nconst = load_subject(s, d)
        lab = L[s]
        print(' soggetto %d: %d righe (immagini, fMRI mediata sulle ripetizioni) x %d vertici (%d costanti eliminati)'
              % (s, len(lab), F[s].shape[1], nconst))
        print('   condivise %d | train/val/test globali %d/%d/%d | di cui condivise train/val/test %d/%d/%d'
              % (np.isin(lab, shared_ids).sum(), (masks['train_mask'][lab] > 0).sum(), (masks['val_mask'][lab] > 0).sum(),
                 (masks['test_mask'][lab] > 0).sum(), (masks['train_mask_shared'][lab] > 0).sum(),
                 (masks['val_mask_shared'][lab] > 0).sum(), (masks['test_mask_shared'][lab] > 0).sum()))
    print(' divisione globale: id in train&test_shared %d, val&test_shared %d, train_shared&test_shared %d (devono essere 0)'
          % (((masks['train_mask'] > 0) & (masks['test_mask_shared'] > 0)).sum(),
             ((masks['val_mask'] > 0) & (masks['test_mask_shared'] > 0)).sum(),
             ((masks['train_mask_shared'] > 0) & (masks['test_mask_shared'] > 0)).sum()))

    # --- come load_data_and_encoders
    s1, s2 = a.s1, a.s2
    z1, z2 = np.zeros((len(L[s1]), 1)), np.zeros((len(L[s2]), 1))
    m3 = (masks['train_mask'], masks['val_mask'], masks['test_mask'])
    m3s = (masks['train_mask_shared'], masks['val_mask_shared'], masks['test_mask_shared'])
    o1 = Split_data_new(z1, F[s1], L[s1], *m3)            # tutte le righe del soggetto nei train/val/test globali
    o2 = Split_data_new(z2, F[s2], L[s2], *m3)
    p1 = Split_data_new(z1, F[s1], L[s1], *m3s, Image_labels_second_subj=L[s2])   # condivise viste da entrambi
    p2 = Split_data_new(z2, F[s2], L[s2], *m3s, Image_labels_second_subj=L[s1])
    tr1_lab, tr2_lab = o1[6], o2[6]
    trs_lab1, vas_lab1, tes_lab1 = p1[6], p1[7], p1[8]
    trs_lab2, vas_lab2, tes_lab2 = p2[6], p2[7], p2[8]
    ns_pool1 = tr1_lab[~np.isin(tr1_lab, trs_lab1)]       # mask_ns_1: train globale meno le condivise di train comuni
    ns_pool2 = tr2_lab[~np.isin(tr2_lab, trs_lab2)]

    print('\n== 2. Insiemi della coppia %d -> %d ==' % (s1, s2))
    print(' condivise viste da entrambi: train %d, val %d, test %d' % (len(trs_lab1), len(vas_lab1), len(tes_lab1)))
    print(' immagini di test allineate (stesse label, stesso ordine): %s' % np.array_equal(tes_lab1, tes_lab2))
    print(' pool "non condivisi" di training: sogg.%d %d (di cui condivise viste solo da lui: %d), sogg.%d %d (%d)'
          % (s1, len(ns_pool1), np.isin(ns_pool1, shared_ids).sum(), s2, len(ns_pool2), np.isin(ns_pool2, shared_ids).sum()))
    print(' ordine del pool: righe in ordine di subjectim; i "primi N" sono i primi N di questo ordine (non un campione casuale)')

    print('\n Condizione | sogg.1: coppie fMRI-fMRI / fMRI reali usate | sogg.2: coppie / fMRI reali usate | encoder caricati')
    print('   S200     | 200 condivise reali (s1,s2) / 200        | 200 / 200     | nessuno (ref=1, solo loss fMRI-fMRI)')
    print('   S700     | 700 condivise reali (s1,s2) / 700        | 700 / 700     | nessuno (ref=1, solo loss fMRI-fMRI)')
    for n in NS:
        print('   NS%-6d | %4d (fMRI reale s1 vs encoder s2 sulle stesse immagini) / %d | - / %d (NON tagliato a %d) | '
              'exp_s_0_exp_ns_%d di entrambi' % (n, min(n, 1000), min(n, len(ns_pool1)), len(ns_pool2), n, n))

    print('\n== 3. Controlli di fuga verso le %d immagini di test ==' % len(tes_lab1))
    tot = 0
    tot += overlap('condivise di training (S200/S700) sogg.1', trs_lab1, tes_lab1)
    tot += overlap('pool non condivisi sogg.1 (trasformazione ed encoder sogg.1)', ns_pool1, tes_lab1)
    tot += overlap('pool non condivisi sogg.2 (trasformazione ed encoder sogg.2)', ns_pool2, tes_lab2)
    tot += overlap('train globale sogg.1 (encoder: train_images_1 prima del taglio)', tr1_lab, tes_lab1)
    tot += overlap('train globale sogg.2', tr2_lab, tes_lab2)
    tot += overlap('validazione condivisa (solo monitoraggio)', vas_lab1, tes_lab1)
    print('   totale sovrapposizioni: %d' % tot)

    # --- 4. riferimenti indipendenti dal modello
    X_tr, Y_tr = p1[3], p2[3]           # condivise di training, righe allineate per label
    X_va, Y_va = p1[4], p2[4]
    X_te, Y_te = p1[5], p2[5]
    assert np.array_equal(p1[6], p2[6]) and np.array_equal(p1[7], p2[7])
    print('\n== 4. Riferimenti indipendenti dal modello (stessa metrica: media della corr. per vertice sul test) ==')
    for n_tr in (200, 700):
        best = None
        for alpha in (0.01, 0.1, 1, 10, 100):
            rv = corr_cols(ridge_dual(X_tr[:n_tr], Y_tr[:n_tr], X_va, alpha), Y_va).mean()
            if best is None or rv > best[1]:
                best = (alpha, rv)
        r = corr_cols(ridge_dual(X_tr[:n_tr], Y_tr[:n_tr], X_te, best[0]), Y_te)
        print('   ridge lineare %d->%d con %d condivise (alpha %.2g, val %.3f): test media %.4f, mediana %.4f, p75 %.4f, p90 %.4f'
              % (s1, s2, n_tr, best[0], best[1], r.mean(), np.median(r), np.percentile(r, 75), np.percentile(r, 90)))
    # distribuzione della "variabilita' tra immagini" del target sul test (quanto segnale c'e' da predire)
    sd = Y_te.std(0)
    print('   target sul test: deviazione standard per vertice tra le immagini: mediana %.3f (z-score per sessione, '
          'mediato sulle ripetizioni)' % np.median(sd))
    print('   NB: in train_transformation la metrica e\' identica (test_model_and_print sulle stesse %d immagini).' % len(X_te))


if __name__ == '__main__':
    main()

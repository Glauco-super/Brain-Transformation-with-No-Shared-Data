"""
Fase C (Fig. 4a, linea ciano) - correlazione della MAPPATURA ANATOMICA tra tutte le 56 coppie NSD.

Per ogni coppia ordinata (sorgente i, target j):
  - insieme di test = immagini shared di test viste da entrambi, ricavato ESATTAMENTE come nelle
    trasformazioni (Utils.NSD_load_utils.Split_data_new con test_mask_shared.pt e le label del secondo
    soggetto, vedi load_data_and_encoders in Utils/train_utils.py);
  - fMRI vera del target: FMRI_ordered_10k del target, senza le colonne costanti (come Load_NSD_data);
  - "predizione" anatomica: fMRI del sorgente negli stessi vertici fsaverage del target, presa dai file
    di preproc/build_nsd_anatomical.py (stessa pipeline, unione dei vertici degli 8 soggetti);
  - metrica: correlazione di Pearson per vertice sulle immagini di test, NaN -> 0 (come test_model_and_print),
    poi media / mediana / 75 / 90 percentile.

Uscita (in --out-dir):
  transf_anatomical_NSD_fsaverage_corr_calc_mat.npy  forma (4 statistiche {mean, median, p75, p90}, 8, 8),
      indicizzata [stat, sorgente-1, target-1] come nel notebook degli autori; diagonale NaN
  fig4_anatomical_pairs.csv                           una riga per coppia

Uso (dalla cartella del repository, ambiente b2b_nvtf):
    python analysis/fig4_anatomical.py [--anat-dir ...] [--out-dir ...]
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from Utils.NSD_load_utils import Split_data_new
from Utils.params.param_NSD_load import save_dir, func_type, processing_type

SUBJECTS = list(range(1, 9))
STATS = ['mean', 'median', 'p75', 'p90']


def load_subject(s, nsd_dir):
    """fMRI e label come Load_NSD_data (colonne costanti eliminate), senza caricare le immagini."""
    tag = '_' + func_type + '_' + processing_type
    fmri = torch.load(nsd_dir + 'FMRI_ordered_10k_subj0%d%s.pt' % (s, tag))
    keep = (fmri.std(0) != 0).numpy()                  # stesso criterio di ind_out in Load_NSD_data
    labels = torch.transpose(torch.load(nsd_dir + 'Images_ordered_10k_labels_subj0%d%s.pt' % (s, tag)), 0, 1).numpy()[0]
    return fmri.numpy()[:, keep], keep, labels


def corr_stats(x, y):
    xm = x - x.mean(0); ym = y - y.mean(0)
    with np.errstate(invalid='ignore', divide='ignore'):
        r = (xm * ym).sum(0) / np.sqrt((xm ** 2).sum(0) * (ym ** 2).sum(0))
    r = np.nan_to_num(r)
    return [float(np.mean(r)), float(np.median(r)), float(np.percentile(r, 75)), float(np.percentile(r, 90))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--nsd-dir', default=save_dir, help='file preprocessati NSD (predefinito: B2B_NSD_DIR / param_paths)')
    ap.add_argument('--anat-dir', default=None, help='file di build_nsd_anatomical.py (predefinito: <nsd-dir>/anatomical)')
    ap.add_argument('--out-dir', default='/scratch_share/islab/glauco.rinaldi/models/fig4/analysis')
    a = ap.parse_args()
    nsd_dir = os.path.join(a.nsd_dir, '')
    anat_dir = a.anat_dir or os.path.join(nsd_dir, 'anatomical')
    os.makedirs(a.out_dir, exist_ok=True)

    masks = [torch.load(nsd_dir + fn) for fn in ('train_mask_shared.pt', 'val_mask_shared.pt', 'test_mask_shared.pt')]
    data, union = {}, {}
    for s in SUBJECTS:
        fmri, keep, labels = load_subject(s, nsd_dir)
        vert = np.load(nsd_dir + 'vertices_subj0%d.npy' % s)[keep]
        data[s] = (fmri, labels, vert)
        print('soggetto %d: fMRI %s (colonne costanti eliminate: %d)' % (s, fmri.shape, int((~keep).sum())), flush=True)
    # Se tutti i soggetti hanno gli stessi vertici (dati costruiti con --vertices-file, come gli autori), la
    # mappatura anatomica e' colonna per colonna e bastano i file preprocessati; altrimenti servono i file
    # dell'unione dei vertici di preproc/build_nsd_anatomical.py.
    same_vertices = all(np.array_equal(data[s][2], data[1][2]) for s in SUBJECTS)
    print('stessi vertici per tutti i soggetti: %s' % same_vertices, flush=True)
    for s in SUBJECTS:
        if same_vertices:
            fmri, labels, vert = data[s]
            union[s] = (fmri, labels.astype(np.int64), vert)    # "unione" = i vertici comuni, righe = tutte
        else:
            u = np.load(os.path.join(anat_dir, 'fmri_shared_union_subj0%d.npz' % s))
            union[s] = (u['fmri'], u['labels'].astype(np.int64), u['vertices'])

    mat = np.full((len(STATS), 8, 8), np.nan)
    rows, max_self_diff = [], 0.0
    for i in SUBJECTS:
        for j in SUBJECTS:
            if i == j:
                continue
            fi, li, _ = data[i]
            fj, lj, vj = data[j]
            dummy_i, dummy_j = np.zeros((len(li), 1)), np.zeros((len(lj), 1))
            # stessa chiamata di load_data_and_encoders (soggetto 1 = i, soggetto 2 = j)
            out_i = Split_data_new(dummy_i, fi, li, *masks, Image_labels_second_subj=lj)
            out_j = Split_data_new(dummy_j, fj, lj, *masks, Image_labels_second_subj=li)
            lab_i, lab_j = out_i[8], out_j[8]
            assert np.array_equal(lab_i, lab_j), 'immagini di test non allineate per %d->%d' % (i, j)
            y = out_j[5]                                    # fMRI vera del target sulle immagini di test

            uf, ul, uv = union[i]
            r_idx = np.searchsorted(ul, lab_j) if np.all(np.diff(ul) > 0) else np.array([np.nonzero(ul == l)[0][0] for l in lab_j])
            assert np.array_equal(ul[r_idx], lab_j.astype(np.int64))
            c_idx = np.arange(len(vj)) if np.array_equal(uv, vj) else np.searchsorted(uv, vj)
            assert np.array_equal(uv[c_idx], vj)
            x = uf[r_idx][:, c_idx]                         # fMRI del sorgente negli stessi vertici del target

            # controllo: l'unione del target sui suoi vertici deve riprodurre y
            ufj, ulj, uvj = union[j]
            yj = ufj[np.array([np.nonzero(ulj == l)[0][0] for l in lab_j])][:, np.arange(len(vj)) if np.array_equal(uvj, vj) else np.searchsorted(uvj, vj)]
            max_self_diff = max(max_self_diff, float(np.abs(yj - y).max()))

            st = corr_stats(x, y)
            mat[:, i - 1, j - 1] = st
            rows.append(dict(s1=i, s2=j, n_test=len(lab_j), n_voxels=y.shape[1], **dict(zip(STATS, st))))

    import pandas as pd
    df = pd.DataFrame(rows)
    np.save(os.path.join(a.out_dir, 'transf_anatomical_NSD_fsaverage_corr_calc_mat.npy'), mat)
    df.to_csv(os.path.join(a.out_dir, 'fig4_anatomical_pairs.csv'), index=False)
    print('\nCONTROLLO unione vs file preprocessati sul test (tutte le coppie): diff max %.2e' % max_self_diff)
    print('immagini di test per coppia: min %d, max %d' % (df.n_test.min(), df.n_test.max()))
    print('mappatura anatomica, 56 coppie: media %.4f, SD %.4f (notebook autori: M=0.1968, SD=0.0458)'
          % (df['mean'].mean(), df['mean'].std(ddof=1)))
    print('\nmatrice (media; righe = sorgente, colonne = target):')
    print(np.array2string(mat[0], precision=3, suppress_small=True))
    print('\nsalvato in', a.out_dir)


if __name__ == '__main__':
    main()

"""
Caricamento dei dati LAION-fMRI preprocessati (preproc/build_laion_data.py), con la stessa uscita di
Utils.NSD_load_utils.Load_NSD_data, cosi' il resto del codice li tratta come i dati NSD.

Differenze rispetto a NSD:
  - cartella e split: LAION_DATA_DIR (variabile B2B_LAION_DIR) e LAION_SPLIT (B2B_LAION_SPLIT, 'tau' o
    'random'); le maschere train/val/test sono in <cartella>/splits/<split>/;
  - fMRI: il file principale media al piu' 4 ripetizioni per immagine (condivise e uniche con la stessa
    qualita' in addestramento). Per le righe di TEST dello split scelto i valori vengono presi dal file
    "_allrep" (media di tutte le ripetizioni): dati di test della qualita' migliore disponibile;
  - i file contengono solo tensori torch (niente array numpy): qui vengono convertiti in numpy con i tipi
    dei file NSD della demo (maschere float64 lunghe N+1, indicizzate con la label in base 1).
"""
import os

import numpy as np
import torch

from Utils.params.param_paths import LAION_DATA_DIR, LAION_SPLIT, LAION_FUNC_TYPE, LAION_PROC_TYPE

MASK_NAMES = ('train_mask_shared', 'val_mask_shared', 'test_mask_shared', 'train_mask', 'val_mask', 'test_mask')


def _load(path):
    x = torch.load(path)
    return x.numpy() if torch.is_tensor(x) else np.asarray(x)


def Load_LAION_data(cur_subj_num, save_dir=LAION_DATA_DIR, split=LAION_SPLIT):
    tag = '_' + LAION_FUNC_TYPE + '_' + LAION_PROC_TYPE
    split_dir = os.path.join(save_dir, 'splits', split, '')
    if not os.path.isdir(split_dir):
        raise SystemExit('split LAION "%s" non trovato: %s (B2B_LAION_SPLIT = tau o random)' % (split, split_dir))
    print('dati LAION subj0%d: %s (split %s)' % (cur_subj_num, save_dir, split), flush=True)

    fmri = _load(save_dir + 'FMRI_ordered_10k_subj0%d%s.pt' % (cur_subj_num, tag)).astype(np.float32)
    fmri_all = _load(save_dir + 'FMRI_ordered_10k_subj0%d%s_allrep.pt' % (cur_subj_num, tag)).astype(np.float32)
    labels = _load(save_dir + 'Images_ordered_10k_labels_subj0%d%s.pt' % (cur_subj_num, tag)).astype(np.float32)
    masks = {k: _load(split_dir + k + '.pt').astype(np.float64) for k in MASK_NAMES}

    # righe di test dello split: tutte le ripetizioni
    test_rows = masks['test_mask'][labels[:, 0].astype(int)] > 0
    fmri[test_rows] = fmri_all[test_rows]
    del fmri_all
    print('LAION subj0%d: %d righe, %d di test con tutte le ripetizioni' % (cur_subj_num, len(fmri), int(test_rows.sum())))

    # come in Load_NSD_data: si escludono i voxel costanti
    keep = fmri.std(0) != 0
    fmri = fmri[:, keep]

    images = _load(save_dir + 'Images_ordered_10k_subj0%d%s.pt' % (cur_subj_num, tag)).astype(np.float32) / 255.0
    shared_mask = _load(save_dir + 'shared_mask.pt').astype(bool)
    shared_all_indexes = _load(split_dir + 'shared_all_indexes_subj0%d.pt' % cur_subj_num).astype(np.int64)

    return fmri, images, labels.T, \
        masks['train_mask_shared'], masks['val_mask_shared'], masks['test_mask_shared'], \
        masks['train_mask'], masks['val_mask'], masks['test_mask'], shared_mask, shared_all_indexes

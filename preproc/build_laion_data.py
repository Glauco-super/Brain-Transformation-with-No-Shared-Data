"""
Costruisce i file LAION-fMRI preprocessati nel formato dei file NSD che il codice degli autori si aspetta
(FMRI_ordered_10k_..., Images_ordered_10k_..., maschere train/val/test), letti da
Utils/LAION_load_utils.Load_LAION_data (dataset 2 negli script di addestramento).

Due passi:

  --splits      (una volta, comune a tutti i soggetti) tabella globale delle immagini e divisioni
                train/val/test in <out>/splits/tau/ e <out>/splits/random/
  --subj N      (per soggetto) fMRI, immagini, righe e voxel del soggetto N (1, 3, 5, 6, 7)

Scelte (decise il 07/12/2026, vedi il documento di progetto claude/laion-fase2-preproc.md):

  id globali    label = riga di task-images_metadata.csv + 1 (in base 1, come gli id NSD): le maschere sono
                vettori float64 lunghi N+1 indicizzati con la label, come quelle della demo NSD (73001).
  divisioni     tau: split ufficiale del pacchetto (pool "pooled", identico per tutti i soggetti, 80/20);
                random: split globale casuale con la stessa frazione di test di tau, stratificato condivise/uniche;
                i duplicati esatti (stessi pixel) restano dalla stessa parte.
                In entrambi: le 240 immagini NSD e le 371 OOD sono escluse da train, val e test (maschere a parte
                nsd240_mask.pt e ood_mask.pt). Validazione: --val-frac dell'addestramento, stratificata.
  righe         immagini viste almeno una volta nelle sessioni scelte (--sessions), prima le condivise
                e poi le uniche, ciascun gruppo in ordine di label.
  fMRI          per ogni sessione z-score di ogni voxel su tutti i trial della sessione (ddof=1, come NSD),
                poi media delle ripetizioni. Due file: il principale usa al piu' le prime --max-train-reps (4)
                ripetizioni in ordine cronologico, cosi' condivise (12 ripetizioni) e uniche (4) hanno la stessa
                qualita' in addestramento; "_allrep" usa tutte le ripetizioni ed e' usato solo per le righe di test.
  voxel         i --n-vox (10000) voxel della brain mask (res-1pt8, stessa griglia dei beta) con ncsnr piu' alto,
                in ordine di indice. ncsnr calcolato da noi con la formula di NSD/LAION (--ncsnr-set):
                  train  (predefinito, deciso il 16/12/2026) immagini uniche E condivise che non sono di test in
                         nessuno dei due split, NSD e OOD escluse (riservate a test futuri), al piu' le prime
                         --max-train-reps (4) ripetizioni: le stesse prove usate in addestramento, quindi uniche e
                         condivise di addestramento ricevono lo stesso (piccolo) vantaggio dalla selezione;
                  unique (versione del 10-12/12/2026) solo le uniche non di test.
                Niente dati di test nella selezione. Voxel con NaN o costanti in qualche sessione: esclusi.
                Confronto con i noise ceiling forniti (4rep, 12rep, Allrep).
  immagini      immagine come mostrata (PNG trasparenti composte sul grigio medio), Utils.image_functions.image_prepare
                a 112, salvate in uint8.

Formato: tensori torch salvati con la serializzazione legacy (leggibili anche dal torch dell'ambiente b2b_nvtf);
niente array numpy dentro i .pt, perche' i pickle di numpy 2 non si aprono con numpy 1.x.

Uso (ambiente laion, dalla cartella del repository):
    python preproc/build_laion_data.py --splits
    python preproc/build_laion_data.py --subj 1 [--sessions 1-30] [--out-dir ...]
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

LAION_DIR = '/scratch_share/islab/glauco.rinaldi/datasets/LAION_fMRI'
OUT_DIR = '/scratch_share/islab/glauco.rinaldi/processed/LAION/T1w'
SUBJECTS = (1, 3, 5, 6, 7)
SPLITS = ('tau', 'random')
MASK_NAMES = ('train_mask', 'val_mask', 'test_mask', 'train_mask_shared', 'val_mask_shared', 'test_mask_shared')


# ----------------------------------------------------------------------------------------------- utilita'
def parse_sessions(text):
    """'1-30,32-34' -> [1, ..., 30, 32, 33, 34]"""
    out = []
    for part in str(text).split(','):
        part = part.strip()
        if not part:
            continue
        if '-' in part:
            lo, hi = part.split('-')
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


def save_pt(x, path):
    """Salva come tensore torch (serializzazione legacy). Le stringhe non sono ammesse."""
    import torch
    t = torch.from_numpy(np.ascontiguousarray(x))
    torch.save(t, path, _use_new_zipfile_serialization=False)


def glob_one(pattern, what):
    hits = sorted(glob.glob(pattern, recursive=True))
    if len(hits) != 1:
        raise SystemExit('%s: attesi 1 file per %s, trovati %d' % (what, pattern, len(hits)))
    return hits[0]


# ----------------------------------------------------------------------------------------------- metadata
def load_metadata(laion_dir):
    """Tabella globale delle immagini: label (riga + 1) e flag condivisa / NSD / OOD."""
    import pandas as pd
    md = pd.read_csv(glob_one(os.path.join(laion_dir, '**', 'task-images_metadata.csv'), 'metadata'))
    md = md.reset_index(drop=True)
    md.insert(0, 'label', np.arange(1, len(md) + 1))
    # valori di dataset (pilota 10/12/2026): LAION, THINGSplus, THINGS, OOD, NSD
    ds = md['dataset'].astype(str).str.strip().str.upper()
    md['is_shared'] = md['unique_or_shared'].astype(str).str.lower().str.startswith('shared')
    md['is_nsd'] = ds == 'NSD'
    md['is_ood'] = ds == 'OOD'
    if md['is_nsd'].sum() != 240 or md['is_ood'].sum() != 371:
        print('ATTENZIONE: NSD %d (attese 240), OOD %d (attese 371)' % (md['is_nsd'].sum(), md['is_ood'].sum()))
    if md['image_name'].duplicated().any():
        raise SystemExit('nomi di immagine duplicati nel metadata')
    return md


# ----------------------------------------------------------------------------------------------- divisioni
def stratified_pick(labels, is_shared, frac, rng, groups=None):
    """Sceglie circa una frazione frac di labels, separatamente tra condivise e uniche.
    groups (opzionale, uno per label): immagini dello stesso gruppo (duplicati) vengono scelte o
    scartate insieme; un gruppo con almeno un'immagine condivisa conta tra le condivise.
    Senza groups ogni immagine e' un gruppo a se'."""
    labels = np.asarray(labels)
    groups = labels if groups is None else np.asarray(groups)
    g_shared = {}
    for g, s in zip(groups, is_shared):
        g_shared[g] = g_shared.get(g, False) or bool(s)
    flag_of = np.array([g_shared[g] for g in groups])
    out = []
    for flag in (True, False):
        m = flag_of == flag
        lab, grp = labels[m], groups[m]
        k = int(round(frac * len(lab)))
        ug, size = np.unique(grp, return_counts=True)
        size_of = dict(zip(ug, size))
        chosen, n = [], 0
        for g in rng.permutation(ug):
            if n >= k:
                break
            chosen.append(g)
            n += size_of[g]
        out.append(lab[np.isin(grp, chosen)])
    return np.sort(np.concatenate(out))


def duplicate_groups(laion_dir, names):
    """Gruppo di duplicati esatti per immagine: md5 dei pixel dell'immagine come mostrata.
    Il pacchetto LAION non espone i duplicati che usa nei suoi split (pilota 10/12/2026)."""
    import hashlib
    stim = load_stimuli_any(laion_dir)
    h = []
    for i, name in enumerate(names):
        h.append(hashlib.md5(np.asarray(stim.images.get(name).convert('RGB')).tobytes()).hexdigest())
        if (i + 1) % 5000 == 0:
            print('  impronte immagini %d/%d' % (i + 1, len(names)), flush=True)
    _, gid = np.unique(np.array(h), return_inverse=True)
    return gid


def masks_from_sets(n, train, val, test, shared_labels):
    m = {}
    for name, lab in (('train_mask', train), ('val_mask', val), ('test_mask', test)):
        v = np.zeros(n + 1, np.float64)
        v[lab] = 1
        m[name] = v
        vs = v.copy()
        vs[np.setdiff1d(np.arange(n + 1), shared_labels)] = 0
        m[name + '_shared'] = vs
    return m


def split_tau(md):
    """Split tau ufficiale del pacchetto, pool 'pooled' (identico per tutti i soggetti)."""
    import laion_fmri.splits as sp
    tr, te = sp.get_train_test_ids('tau', pool='pooled')
    name2lab = dict(zip(md['image_name'], md['label']))
    miss = [n for n in list(tr) + list(te) if n not in name2lab]
    if miss:
        raise SystemExit('tau: %d nomi non nel metadata, es. %s' % (len(miss), miss[:3]))
    return np.array(sorted(name2lab[n] for n in tr)), np.array(sorted(name2lab[n] for n in te))


def build_splits(a):
    out = a.out_dir
    os.makedirs(out, exist_ok=True)
    md = load_metadata(a.laion_dir)
    n = len(md)
    lab = md['label'].to_numpy()
    shared = md['is_shared'].to_numpy()
    nsd, ood = md['is_nsd'].to_numpy(), md['is_ood'].to_numpy()
    usable = ~nsd & ~ood                                   # immagini ammesse in train/val/test
    print('immagini: %d (condivise %d, NSD %d, OOD %d, utilizzabili %d)'
          % (n, shared.sum(), nsd.sum(), ood.sum(), usable.sum()), flush=True)
    md.to_csv(os.path.join(out, 'images_index.csv'), index=False)

    # maschere globali (indipendenti dallo split)
    sm = np.zeros(n, bool); sm[lab[shared] - 1] = True          # come shared_mask.pt di NSD (indice id-1)
    save_pt(sm, os.path.join(out, 'shared_mask.pt'))
    for name, flag in (('nsd240_mask', nsd), ('ood_mask', ood)):
        v = np.zeros(n + 1, np.float64); v[lab[flag]] = 1
        save_pt(v, os.path.join(out, name + '.pt'))

    # tau (ufficiale) -> test; frazione di test usata anche per lo split casuale
    tau_tr, tau_te = split_tau(md)
    cover = np.zeros(n + 1, int); cover[tau_tr] += 1; cover[tau_te] += 1
    reg = lab[~ood]
    print('tau pooled: train %d, test %d, immagini regolari coperte una sola volta: %s'
          % (len(tau_tr), len(tau_te), bool(np.all(cover[reg] == 1))), flush=True)
    keep = np.zeros(n + 1, bool); keep[lab[usable]] = True
    tau_tr, tau_te = tau_tr[keep[tau_tr]], tau_te[keep[tau_te]]
    test_frac = len(tau_te) / float(len(tau_tr) + len(tau_te))

    # duplicati esatti tra le immagini utilizzabili: nello split casuale restano dalla stessa parte
    u_lab, u_sh = lab[usable], shared[usable]
    gid = duplicate_groups(a.laion_dir, md['image_name'].to_numpy()[usable])
    n_grp_dup = int((np.bincount(gid) > 1).sum())
    grp_of = np.zeros(n + 1, np.int64); grp_of[u_lab] = gid
    te_mask = np.zeros(n + 1, bool); te_mask[tau_te] = True
    cnt = np.bincount(gid)
    n_te = np.bincount(gid, weights=te_mask[u_lab].astype(float))
    split_grp = int(((n_te > 0) & (n_te < cnt)).sum())     # gruppi con immagini sia in train sia in test
    print('duplicati esatti: %d gruppi con piu di un\'immagine (%d immagini); gruppi divisi tra train e test in tau: %d'
          % (n_grp_dup, int(np.bincount(gid)[np.bincount(gid) > 1].sum()), split_grp), flush=True)
    rng = np.random.default_rng(a.seed)
    rnd_te = stratified_pick(u_lab, u_sh, test_frac, rng, groups=gid)
    rnd_tr = np.setdiff1d(u_lab, rnd_te)

    summary = {'n_images': n, 'nsd': int(nsd.sum()), 'ood': int(ood.sum()), 'usable': int(usable.sum()),
               'test_frac': test_frac, 'val_frac': a.val_frac, 'seed': a.seed}
    sh_lab = lab[shared]
    is_sh = np.zeros(n + 1, bool); is_sh[sh_lab] = True
    for name, (tr, te) in (('tau', (tau_tr, tau_te)), ('random', (rnd_tr, rnd_te))):
        rng_v = np.random.default_rng(a.seed + 1)
        va = stratified_pick(tr, is_sh[tr], a.val_frac, rng_v, groups=grp_of[tr])
        tr = np.setdiff1d(tr, va)
        assert not (set(tr) & set(va) or set(tr) & set(te) or set(va) & set(te))
        d = os.path.join(out, 'splits', name)
        os.makedirs(d, exist_ok=True)
        m = masks_from_sets(n, tr, va, te, sh_lab)
        for k, v in m.items():
            save_pt(v, os.path.join(d, k + '.pt'))
        cnt = {k: int(v.sum()) for k, v in m.items()}
        summary[name] = cnt
        print('%-6s %s' % (name, cnt), flush=True)
    # quanto si sovrappongono i due test (atteso ~ frazione di test, se tau e' "diverso" dal caso)
    te_tau, te_rnd = set(tau_te.tolist()), set(rnd_te.tolist())
    summary['test_overlap_tau_random'] = len(te_tau & te_rnd)
    print('immagini di test in comune tra tau e random: %d' % len(te_tau & te_rnd), flush=True)
    with open(os.path.join(out, 'splits', 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=1)
    print('divisioni salvate in', os.path.join(out, 'splits'), flush=True)


def load_split_masks(out_dir, n):
    """Legge le maschere salvate da build_splits -> {split: {nome: array float64}}."""
    import torch
    res = {}
    for s in SPLITS:
        res[s] = {}
        for k in MASK_NAMES:
            v = torch.load(os.path.join(out_dir, 'splits', s, k + '.pt')).numpy()
            assert len(v) == n + 1, (s, k, len(v), n)
            res[s][k] = v
    return res


# ----------------------------------------------------------------------------------------------- lettura NIfTI
def nifti_layout(path):
    """(shape, dtype, offset dei dati, slope, intercept) come li usa nibabel per leggere i dati.
    Si prendono dall'ArrayProxy (img.dataobj) e non dall'header: i beta LAION hanno vox_offset = 0
    nell'header (pilota 10/12/2026), e nibabel lo corregge al vero inizio dei dati."""
    import nibabel as nib
    img = nib.load(path)
    p = img.dataobj
    if getattr(p, 'order', 'F') != 'F':
        raise SystemExit('%s: ordine dei dati %s, atteso F' % (path, p.order))
    slope = getattr(p, 'slope', 1.0)
    inter = getattr(p, 'inter', 0.0)
    slope = 1.0 if slope is None or not np.isfinite(slope) or slope == 0 else float(slope)
    inter = 0.0 if inter is None or not np.isfinite(inter) else float(inter)
    return tuple(int(s) for s in img.shape), np.dtype(p.dtype), int(p.offset), slope, inter


def _open_gz(path):
    if not path.endswith('.gz'):
        return open(path, 'rb')
    try:
        from isal import igzip
        return igzip.open(path, 'rb')
    except ImportError:
        import gzip
        return gzip.open(path, 'rb')


def stream_volumes(path, flat_idx, max_vol=None, layout=None):
    """Legge un NIfTI 4D un volume alla volta (decompressione sequenziale, memoria ~ un volume) e
    restituisce (t, valori dei voxel flat_idx) in float32. flat_idx: indici del volume 3D appiattito
    in ordine Fortran (l'ordine dei dati su disco nel formato NIfTI)."""
    shape, dtype, offset, slope, inter = layout or nifti_layout(path)
    nvox = int(np.prod(shape[:3]))
    nt = shape[3] if len(shape) > 3 else 1
    if max_vol is not None:
        nt = min(nt, max_vol)
    nbytes = nvox * dtype.itemsize
    with _open_gz(path) as f:
        f.read(offset)
        for t in range(nt):
            buf = f.read(nbytes)
            if len(buf) != nbytes:
                raise IOError('%s: volume %d incompleto' % (path, t))
            v = np.frombuffer(buf, dtype=dtype)[flat_idx].astype(np.float32)
            if slope != 1.0 or inter != 0.0:
                v = v * np.float32(slope) + np.float32(inter)
            yield t, v


def load_volume_flat(path, flat_idx=None):
    import nibabel as nib
    img = nib.load(path)
    d = np.asarray(img.dataobj, np.float32).ravel(order='F')
    return (d if flat_idx is None else d[flat_idx]), img


def brain_mask_index(laion_dir, subj):
    """Indici (ordine Fortran) dei voxel della brain mask res-1pt8, shape 3D e affine della griglia."""
    p = glob_one(os.path.join(laion_dir, 'derivatives', 'anatomical', 'sub-%02d' % subj, '**',
                              '*res-1pt8*desc-brain_mask.nii*'), 'brain mask')
    d, img = load_volume_flat(p)
    return np.flatnonzero(d > 0), img.shape[:3], img.affine


def session_files(laion_dir, subj, ses):
    base = os.path.join(laion_dir, 'derivatives', 'glmsingle-tedana', 'sub-%02d' % subj, 'ses-%02d' % ses, 'func')
    return (glob_one(os.path.join(base, '*desc-SingletrialBetas_statmap.nii.gz'), 'beta ses-%02d' % ses),
            glob_one(os.path.join(base, '*desc-SingletrialBetas_trials.tsv'), 'trials ses-%02d' % ses))


def read_trials(tsv, n_vol, name2lab):
    """-> label di ogni volume (array lungo n_vol), in ordine di volume.
    Nel trials.tsv di LAION (pilota 10/12/2026) beta_index e' la posizione del trial DENTRO il run
    (0..86, 12 run da 87 trial = 1044): la riga k del tsv e' il volume k del NIfTI, con i trial in ordine
    di run e poi di beta_index, cioe' in ordine cronologico. Qui si verifica che sia cosi'."""
    import pandas as pd
    t = pd.read_csv(tsv, sep='\t')
    if len(t) != n_vol:
        raise SystemExit('%s: %d trial ma %d volumi' % (tsv, len(t), n_vol))
    if {'run', 'beta_index'} <= set(t.columns):
        run = t['run'].to_numpy().astype(int)
        bi = t['beta_index'].to_numpy().astype(int)
        order_ok = np.all(np.diff(run) >= 0)
        for r in np.unique(run):
            b = bi[run == r]
            order_ok &= np.array_equal(b, np.arange(len(b)))
        if not order_ok:
            raise SystemExit('%s: righe non in ordine (run, beta_index = 0..n-1 in ogni run)' % tsv)
    miss = set(t['label']) - set(name2lab)
    if miss:
        raise SystemExit('%s: %d label non nel metadata, es. %s' % (tsv, len(miss), list(miss)[:3]))
    return np.array([name2lab[x] for x in t['label']], np.int64)


# ----------------------------------------------------------------------------------------------- calcolo
def zscore_inplace(X, chunk=20000):
    """z-score di ogni colonna (voxel) sulle righe (trial), ddof=1, in float64 a blocchi.
    Restituisce la maschera dei voxel non validi (NaN/inf o deviazione standard 0), posti a 0."""
    bad = np.zeros(X.shape[1], bool)
    for c0 in range(0, X.shape[1], chunk):
        x = X[:, c0:c0 + chunk].astype(np.float64)
        m = x.mean(0)
        sd = x.std(0, ddof=1)
        b = ~np.isfinite(x).all(0) | ~(sd > 0)
        z = (x - m) / np.where(b, 1.0, sd)
        z[:, b] = 0
        X[:, c0:c0 + chunk] = z.astype(np.float32)
        bad[c0:c0 + chunk] = b
    return bad


def ncsnr_from_sums(S, Q, n, rows=None, chunk=20000, S4=None, s4_pos=None):
    """ncsnr per voxel dalla somma S e dalla somma dei quadrati Q degli z-score di K immagini con n
    ripetizioni ciascuna (n >= 2): varianza del rumore = media sulle immagini della varianza tra
    ripetizioni (ddof=1); varianza del segnale = max(0, 1 - rumore); ncsnr = sqrt(segnale / rumore).
    rows: righe di S corrispondenti alle K righe di Q (None = tutte), senza copiare S.
    S4, s4_pos: per le righe con piu' ripetizioni (s4_pos >= 0) la somma va presa da S4 (prime ripetizioni),
    coerente con Q e n, che contano solo quelle."""
    rows = np.arange(S.shape[0]) if rows is None else rows
    n = n.astype(np.float64)[:, None]
    from4 = None
    if S4 is not None:
        p4 = s4_pos[rows]
        from4 = np.nonzero(p4 >= 0)[0]
    out = np.zeros(S.shape[1], np.float64)
    noise = np.zeros(S.shape[1], np.float64)
    for c0 in range(0, S.shape[1], chunk):
        s = S[rows, c0:c0 + chunk].astype(np.float64)
        if from4 is not None and len(from4):
            s[from4] = S4[p4[from4], c0:c0 + chunk]
        q = Q[:, c0:c0 + chunk].astype(np.float64)
        var = (q - s * s / n) / (n - 1)
        nv = np.maximum(var.mean(0), 0)
        sig = np.maximum(1.0 - nv, 0)
        with np.errstate(divide='ignore', invalid='ignore'):
            out[c0:c0 + chunk] = np.where(nv > 0, np.sqrt(sig / nv), 0)
        noise[c0:c0 + chunk] = nv
    return out, noise


def nc_percent(ncsnr, n_reps):
    """Noise ceiling in % per la media di n_reps ripetizioni (formula NSD/LAION)."""
    return 100 * ncsnr ** 2 / (ncsnr ** 2 + 1.0 / n_reps)


def top_k_sorted(score, k):
    """Indici dei k punteggi piu' alti, in ordine crescente di indice (come una maschera booleana)."""
    score = np.where(np.isfinite(score), score, -np.inf)
    return np.sort(np.argsort(score, kind='stable')[-k:])


def plan_rows(sessions_labels, md):
    """Righe = immagini viste nelle sessioni; prima le condivise, poi le uniche, in ordine di label.
    Restituisce (labels delle righe, riga di ogni trial per sessione, ripetizione cronologica di ogni trial,
    ripetizioni totali per riga)."""
    seen = np.unique(np.concatenate(sessions_labels))
    shared = md.set_index('label')['is_shared']
    sh = shared.loc[seen].to_numpy()
    rows = np.concatenate([seen[sh], seen[~sh]])
    lab2row = {l: i for i, l in enumerate(rows)}
    counter = np.zeros(len(rows), np.int64)
    trial_rows, trial_rep = [], []
    for labs in sessions_labels:
        r = np.array([lab2row[l] for l in labs], np.int64)
        rep = np.zeros(len(r), np.int64)
        for i, ri in enumerate(r):
            rep[i] = counter[ri]
            counter[ri] += 1
        trial_rows.append(r)
        trial_rep.append(rep)
    return rows, trial_rows, trial_rep, counter


def accumulate_session(Z, rows_t, rep_t, S, S4, s4_pos, Q, q_pos, max_reps):
    """Somma gli z-score di una sessione nelle righe: S (tutte le ripetizioni), S4 (prime max_reps, solo per
    le righe con piu' ripetizioni), Q (quadrati, solo per le righe usate per l'ncsnr e solo per le prime
    max_reps ripetizioni, come S4: per le uniche, con al piu' 4 ripetizioni, sono tutte)."""
    for t in range(Z.shape[0]):
        r = rows_t[t]
        S[r] += Z[t]
        first = rep_t[t] < max_reps
        p = s4_pos[r]
        if p >= 0 and first:
            S4[p] += Z[t]
        p = q_pos[r]
        if p >= 0 and first:
            Q[p] += Z[t] * Z[t]


# ----------------------------------------------------------------------------------------------- immagini
def load_stimuli_any(laion_dir):
    import laion_fmri.stimuli as st
    for dd in (laion_dir, os.path.join(laion_dir, 'stimuli'), None):
        try:
            return st.load_stimuli(dd)
        except Exception:
            continue
    raise SystemExit('stimoli non trovati')


def prepare_images(laion_dir, names, size=112):
    """images.get restituisce gia' l'immagine come mostrata (RGB; le OOD composte sul grigio 128,
    pilota 10/12/2026); la composizione qui sotto resta solo come sicurezza."""
    from PIL import Image
    import laion_fmri.stimuli as st
    from Utils.image_functions import image_prepare
    stim = load_stimuli_any(laion_dir)
    out = np.zeros((len(names), size, size, 3), np.uint8)
    n_alpha = 0
    for i, name in enumerate(names):
        im = stim.images.get(name)
        if im.mode in ('RGBA', 'LA', 'P', 'PA') or 'transparency' in im.info:
            n_alpha += 1
            if hasattr(st, 'as_displayed_rgb'):
                im = st.as_displayed_rgb(im)
            else:   # composizione sul grigio medio di PsychoPy (0.5 per canale)
                im = im.convert('RGBA')
                bg = Image.new('RGBA', im.size, (128, 128, 128, 255))
                im = Image.alpha_composite(bg, im)
        im = np.asarray(im.convert('RGB'))
        out[i] = np.round(image_prepare(im, size) * 255).clip(0, 255).astype(np.uint8)
    return out, n_alpha


# ----------------------------------------------------------------------------------------------- soggetto
def compare_with_laion_nc(a, subj, idx, ncsnr, sel, bad, affine, shape3):
    """Confronto della selezione con i noise ceiling forniti e con laion-general."""
    import pandas as pd
    rep = {}
    ours = nc_percent(ncsnr, 4)
    ok = ~bad
    base = os.path.join(a.laion_dir, 'derivatives', 'glmsingle-tedana', 'sub-%02d' % subj)
    for key in ('4rep', '12rep', 'Allrep'):
        hits = sorted(glob.glob(os.path.join(base, '**', '*desc-Noiseceiling%s*.nii*' % key), recursive=True))
        if not hits:
            rep[key] = 'file non trovato'
            continue
        theirs, _ = load_volume_flat(hits[0], idx)
        theirs = np.nan_to_num(theirs, nan=-np.inf)
        rho = pd.Series(ours[ok]).corr(pd.Series(theirs[ok]), method='spearman')
        top_theirs = top_k_sorted(theirs, len(sel))
        rep[key] = {'spearman_brain': round(float(rho), 4),
                    'overlap_top': round(len(np.intersect1d(sel, top_theirs)) / float(len(sel)), 4),
                    'NC_medio_scelti_loro': round(float(np.mean(theirs[sel])), 3),
                    'NC4_medio_scelti_nostro': round(float(np.mean(ours[sel])), 3)}
    # griglia dei beta (res-1pt8); esiste anche una versione res-1pt5 su un'altra griglia
    rois = glob.glob(os.path.join(a.laion_dir, 'derivatives', 'rois', 'sub-%02d' % subj, '**',
                                  '*res-1pt8_label-laiongeneral_mask.nii*'), recursive=True)
    if rois:
        g, _ = load_volume_flat(sorted(rois)[0], idx)
        rep['laion_general'] = {'file': os.path.basename(sorted(rois)[0]), 'voxel_roi_in_brain': int((g > 0).sum()),
                                'scelti_dentro': int((g[sel] > 0).sum())}
    ijk = np.stack(np.unravel_index(idx, shape3, order='F'), 1)
    xyz = ijk @ affine[:3, :3].T + affine[:3, 3]
    mid = np.median(xyz[:, 0])
    rep['emisferi_approx'] = {'x_mediana_cervello': round(float(mid), 2),
                              'sinistro (x<mediana, RAS)': int((xyz[sel, 0] < mid).sum()),
                              'destro': int((xyz[sel, 0] >= mid).sum())}
    return rep


def build_subject(a):
    from Utils.params.param_paths import LAION_FUNC_TYPE, LAION_PROC_TYPE
    s = a.subj
    out = a.out_dir
    tag = '_%s_%s' % (LAION_FUNC_TYPE, LAION_PROC_TYPE)
    t0 = time.time()
    sessions = parse_sessions(a.sessions)
    print('soggetto sub-%02d, sessioni %s, uscita %s' % (s, a.sessions, out), flush=True)
    md = load_metadata(a.laion_dir)
    n = len(md)
    masks = load_split_masks(out, n)
    name2lab = dict(zip(md['image_name'], md['label']))
    test_any = np.zeros(n + 1, bool)
    for sp in SPLITS:
        test_any |= masks[sp]['test_mask'] > 0

    # --- trial di tutte le sessioni
    files, ses_labels, layouts = [], [], []
    for ses in sessions:
        nii, tsv = session_files(a.laion_dir, s, ses)
        lay = nifti_layout(nii)
        ses_labels.append(read_trials(tsv, lay[0][3], name2lab))
        files.append(nii)
        layouts.append(lay)
    rows, trial_rows, trial_rep, n_all = plan_rows(ses_labels, md)
    R = len(rows)
    info = md.set_index('label').loc[rows]
    is_sh = info['is_shared'].to_numpy()
    print('righe: %d immagini (condivise %d, uniche %d); trial %d; ripetizioni per riga: min %d max %d'
          % (R, is_sh.sum(), (~is_sh).sum(), sum(len(x) for x in ses_labels), n_all.min(), n_all.max()), flush=True)

    # --- voxel candidati
    idx, shape3, affine = brain_mask_index(a.laion_dir, s)
    for lay in layouts:
        if lay[0][:3] != tuple(shape3):
            raise SystemExit('griglia dei beta %s diversa dalla brain mask %s' % (lay[0][:3], shape3))
    V = len(idx)
    print('brain mask: %d voxel' % V, flush=True)

    # --- accumulatori
    n4 = np.minimum(n_all, a.max_train_reps)
    s4_rows = np.nonzero(n_all > a.max_train_reps)[0]
    s4_pos = -np.ones(R, np.int64); s4_pos[s4_rows] = np.arange(len(s4_rows))
    # immagini per l'ncsnr: mai di test (in nessuno dei due split), NSD e OOD escluse (riservate a test futuri)
    usable_r = ~(info['is_nsd'].to_numpy() | info['is_ood'].to_numpy())
    cand = usable_r & ~test_any[rows] & (n4 >= 2)
    if a.ncsnr_set == 'unique':
        cand &= ~is_sh
    q_rows = np.nonzero(cand)[0]
    q_pos = -np.ones(R, np.int64); q_pos[q_rows] = np.arange(len(q_rows))
    q_sh = int(is_sh[q_rows].sum())
    print('righe con piu di %d ripetizioni: %d; righe per l\'ncsnr (--ncsnr-set %s, non di test, prime %d rip.): '
          '%d (uniche %d, condivise %d)' % (a.max_train_reps, len(s4_rows), a.ncsnr_set, a.max_train_reps,
                                          len(q_rows), len(q_rows) - q_sh, q_sh), flush=True)
    gb = (R + len(s4_rows) + len(q_rows)) * V * 4 / 1e9
    print('memoria degli accumulatori: %.1f GB' % gb, flush=True)
    S = np.zeros((R, V), np.float32)
    S4 = np.zeros((len(s4_rows), V), np.float32)
    Q = np.zeros((len(q_rows), V), np.float32)
    bad_any = np.zeros(V, bool)
    bad_count = np.zeros(V, np.int32)

    # --- sessioni
    for k, (ses, nii) in enumerate(zip(sessions, files)):
        nt = layouts[k][0][3]
        X = np.empty((nt, V), np.float32)
        for t, v in stream_volumes(nii, idx, layout=layouts[k]):
            X[t] = v
        bad = zscore_inplace(X)
        bad_any |= bad
        bad_count += bad
        accumulate_session(X, trial_rows[k], trial_rep[k], S, S4, s4_pos, Q, q_pos, a.max_train_reps)
        del X
        print('  ses-%02d: %d trial, voxel non validi %d (%.0f s)' % (ses, nt, int(bad.sum()), time.time() - t0),
              flush=True)

    # --- ncsnr e selezione
    ncsnr, noise = ncsnr_from_sums(S, Q, n4[q_rows], rows=q_rows, S4=S4, s4_pos=s4_pos)
    ncsnr[bad_any] = -np.inf
    sel = top_k_sorted(ncsnr, a.n_vox)
    print('ncsnr: mediana cervello %.3f, soglia top-%d %.3f, voxel esclusi (NaN/costanti) %d'
          % (np.median(ncsnr[np.isfinite(ncsnr)]), a.n_vox, ncsnr[sel].min(), int(bad_any.sum())), flush=True)
    del Q

    # --- fMRI: principale (al piu' max_train_reps ripetizioni) e allrep
    allrep = (S[:, sel] / n_all[:, None]).astype(np.float32)
    main = allrep.copy()
    if len(s4_rows):
        main[s4_rows] = (S4[:, sel] / n4[s4_rows][:, None]).astype(np.float32)
    del S, S4
    print('fMRI %s, NaN %d; righe che differiscono tra principale e allrep: %d'
          % (main.shape, int(np.isnan(main).sum()), int((np.abs(main - allrep).max(1) > 0).sum())), flush=True)
    save_pt(main, os.path.join(out, 'FMRI_ordered_10k_subj0%d%s.pt' % (s, tag)))
    save_pt(allrep, os.path.join(out, 'FMRI_ordered_10k_subj0%d%s_allrep.pt' % (s, tag)))

    # --- righe, label, maschere per riga
    save_pt(rows.astype(np.float32).reshape(-1, 1), os.path.join(out, 'Images_ordered_10k_labels_subj0%d%s.pt' % (s, tag)))
    save_pt(np.arange(R, dtype=np.int64), os.path.join(out, 'iculding_ind_mask_ordered_10k_subj0%d%s.pt' % (s, tag)))
    save_pt(is_sh.astype(np.float32).reshape(-1, 1), os.path.join(out, 'shared_mask_ordered_10k_subj0%d%s.pt' % (s, tag)))
    trial_shared = np.concatenate([is_sh[r] for r in trial_rows])
    save_pt(trial_shared, os.path.join(out, 'shared_mask_subj0%d.pt' % s))     # per trial (in NSD: stringhe)
    for sp in SPLITS:
        tms = masks[sp]['test_mask_shared'] > 0
        save_pt(np.nonzero(tms[rows])[0].astype(np.int64),
                os.path.join(out, 'splits', sp, 'shared_all_indexes_subj0%d.pt' % s))

    # --- tabella delle righe e voxel
    tab = info.reset_index()[['label', 'image_name', 'dataset', 'unique_or_shared', 'n_reps']].copy()
    tab.insert(0, 'row', np.arange(R))
    tab['reps_seen'] = n_all
    tab['reps_main'] = n4
    tab['used_for_ncsnr'] = q_pos >= 0
    for sp in SPLITS:
        st = np.full(R, '', object)
        for k2, nm in (('train_mask', 'train'), ('val_mask', 'val'), ('test_mask', 'test')):
            st[masks[sp][k2][rows] > 0] = nm
        tab['split_' + sp] = st
    tab.to_csv(os.path.join(out, 'rows_subj0%d.csv' % s), index=False)
    ijk = np.stack(np.unravel_index(idx[sel], shape3, order='F'), 1)
    np.savez(os.path.join(out, 'voxels_subj0%d.npz' % s), flat_index_F=idx[sel], ijk=ijk, ncsnr=ncsnr[sel],
             brain_flat_index_F=idx, brain_ncsnr=ncsnr, brain_noise_var=noise, bad_sessions=bad_count,
             shape3=np.array(shape3), affine=affine, sessions=np.array(sessions))

    # --- immagini
    imgs, n_alpha = prepare_images(a.laion_dir, info['image_name'].tolist())
    save_pt(imgs, os.path.join(out, 'Images_ordered_10k_subj0%d%s.pt' % (s, tag)))
    print('immagini %s (con trasparenza: %d) (%.0f s)' % (imgs.shape, n_alpha, time.time() - t0), flush=True)

    # --- confronto con i noise ceiling di LAION
    rep = {'subj': s, 'sessions': a.sessions, 'rows': R, 'brain_voxels': V, 'n_vox': a.n_vox,
           'ncsnr_set': a.ncsnr_set, 'ncsnr_rows': int(len(q_rows)), 'ncsnr_rows_shared': q_sh,
           'max_train_reps': a.max_train_reps,
           'ncsnr_threshold': float(ncsnr[sel].min())}
    rep.update(compare_with_laion_nc(a, s, idx, ncsnr, sel, bad_any, affine, shape3))
    with open(os.path.join(out, 'report_subj0%d.json' % s), 'w') as f:
        json.dump(rep, f, indent=1)
    print(json.dumps(rep, indent=1))
    print('fatto in %.0f s' % (time.time() - t0), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--splits', action='store_true', help='costruisce la tabella globale e le divisioni')
    ap.add_argument('--subj', type=int, default=None, choices=SUBJECTS)
    ap.add_argument('--laion-dir', default=LAION_DIR)
    ap.add_argument('--out-dir', default=OUT_DIR)
    ap.add_argument('--sessions', default='1-30', help="es. '1-30' o '1-30,32-34'")
    ap.add_argument('--n-vox', type=int, default=10000)
    ap.add_argument('--max-train-reps', type=int, default=4)
    ap.add_argument('--ncsnr-set', choices=('train', 'unique'), default='train',
                    help="immagini per l'ncsnr: 'train' = uniche e condivise mai di test (predefinito); "
                         "'unique' = solo uniche (versione del 10-12/12/2026)")
    ap.add_argument('--val-frac', type=float, default=0.1)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    if a.splits:
        build_splits(a)
    if a.subj is not None:
        build_subject(a)
    if not a.splits and a.subj is None:
        ap.error('indicare --splits e/o --subj')


if __name__ == '__main__':
    main()

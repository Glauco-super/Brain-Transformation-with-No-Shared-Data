"""
Fase B - riproduzione della Fig. 6(a) del paper (encoder GOD migliorati da un insegnante).

Legge i CSV scritti da train_encoder.py (uno per esecuzione, variabile B2B_RESULTS_DIR),
costruisce la stessa matrice usata dagli autori in paper_figures.ipynb
(encoders_GOD_corr_calc_mat.npy):

    (tipo {baseline, insegnante GOD s4, insegnante NSD s1}, ripetizione,
     statistica {mean, median, 75, 90}, soggetto GOD 1..5, esempi {300, 600, 900, 1200})

e la usa per:
  1. il grafico a tre pannelli (media sui soggetti, soggetto 2, soggetto 3);
  2. i test statistici del paper (permutation test appaiato, unilaterale, 100000 permutazioni,
     statistica = media delle differenze; d di Cohen), sia per numero di esempi sia aggregati
     su soggetti x ripetizioni x numero di esempi (N = 48 nel paper).

Come nel notebook degli autori, la media "su tutti i soggetti" ESCLUDE il soggetto 4
(che fa da insegnante GOD); --include-subj4 lo aggiunge solo dove esiste (baseline e NSD).

Uso (ambiente con numpy, pandas, scipy>=1.8, matplotlib, ad es. crcns):
    python analysis/fig6a.py --results-dir <cartella CSV> --out-dir <cartella output>
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd

KINDS = ['Baseline', 'Insegnante GOD s4', 'Insegnante NSD s1']
COLORS = ['grey', 'purple', 'C1']
STATS = ['mean', 'median', 'p75', 'p90']
EXAMPLES = [300, 600, 900, 1200]
SUBJECTS = [1, 2, 3, 4, 5]

# Valori del paper LETTI A OCCHIO dalla Fig. 6a (approssimati, +-0.01): solo riferimento visivo.
PAPER = {
    'avg': [[0.16, 0.20, 0.225, 0.25], [0.265, 0.33, 0.36, 0.395], [0.34, 0.39, 0.415, 0.435]],
    2:     [[0.215, 0.30, 0.32, 0.37], [0.35, 0.42, 0.455, 0.49], [0.44, 0.485, 0.505, 0.53]],
    3:     [[0.165, 0.23, 0.31, 0.35], [0.30, 0.39, 0.43, 0.47], [0.39, 0.47, 0.50, 0.52]],
}


def kind_of(row):
    """Tipo di encoder dalla riga del CSV, None se non appartiene a questo esperimento."""
    if row.ref == 1:
        return 0
    if row.teacher_data == 0 and row.teacher == 4:
        return 1
    if row.teacher_data == 1 and row.teacher == 1:
        return 2
    return None


def load_matrix(results_dir):
    files = sorted(glob.glob(os.path.join(results_dir, '*.csv')))
    if not files:
        raise SystemExit('Nessun CSV in ' + results_dir)
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df = df[(df.student_data == 0) & (df.exp_ns == 0) & (df.exp_s.isin(EXAMPLES))]
    df['kind'] = df.apply(kind_of, axis=1)
    df = df[df.kind.notna()]
    df['rep'] = df.run_tag.fillna('').astype(str).map(
        lambda t: int(re.search(r'(\d+)$', t).group(1)) if re.search(r'(\d+)$', t) else 1)
    n_rep = int(df.rep.max())
    mat = np.full((len(KINDS), n_rep, len(STATS), len(SUBJECTS), len(EXAMPLES)), np.nan)
    for _, r in df.iterrows():
        k, rep = int(r.kind), int(r.rep) - 1
        s, e = SUBJECTS.index(int(r.student)), EXAMPLES.index(int(r.exp_s))
        if not np.isnan(mat[k, rep, 0, s, e]):
            print('ATTENZIONE: doppione', KINDS[k], 'rep', rep + 1, 'soggetto', r.student, 'esempi', r.exp_s,
                  '-> tengo l\'ultimo letto')
        mat[k, rep, :, s, e] = [r[st] for st in STATS]
    return mat, df


def report_missing(mat, subjects):
    print('\n== Esecuzioni mancanti (statistica mean) ==')
    any_missing = False
    for k in range(len(KINDS)):
        for s in subjects:
            if k == 1 and s == 4:
                continue  # s4 non puo' essere insegnante di se stesso
            for e, n in enumerate(EXAMPLES):
                miss = [rep + 1 for rep in range(mat.shape[1]) if np.isnan(mat[k, rep, 0, s - 1, e])]
                if miss:
                    any_missing = True
                    print('  %-18s soggetto %d, %4d esempi: rip. %s' % (KINDS[k], s, n, miss))
    if not any_missing:
        print('  nessuna')


def perm_test(a, b, n_resamples=100000):
    """Come nel notebook degli autori: appaiato, unilaterale (a > b), statistica = media delle differenze."""
    from scipy.stats import permutation_test
    mask = ~(np.isnan(a) | np.isnan(b))
    a, b = a[mask], b[mask]
    res = permutation_test((a, b), lambda x, y, axis: np.mean(x - y, axis=axis), vectorized=True,
                           n_resamples=n_resamples, alternative='greater', permutation_type='samples',
                           random_state=0)
    d = (a - b).mean() / (a - b).std(ddof=1)
    return len(a), res.pvalue, d


def stars(p):
    return '***' if p <= 0.001 else '**' if p <= 0.01 else '*' if p <= 0.05 else 'n.s.'


def panel_values(mat, k, subjects):
    """(campioni, esempi): ripetizioni x soggetti appiattiti, statistica mean."""
    m = mat[k, :, 0][:, [s - 1 for s in subjects], :]
    return m.reshape(-1, len(EXAMPLES))


def plot(mat, avg_subjects, out_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    panels = [('Media sui soggetti ' + str(avg_subjects), avg_subjects, 'avg'),
              ('Soggetto 2', [2], 2), ('Soggetto 3', [3], 3)]
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), facecolor='w')
    for ax, (title, subjects, key) in zip(axes, panels):
        for k in range(len(KINDS)):
            subj_k = [s for s in subjects if not (k == 1 and s == 4)]
            v = panel_values(mat, k, subj_k)
            n = np.sum(~np.isnan(v), axis=0)
            mean = np.nanmean(v, axis=0)
            sem = np.nanstd(v, axis=0, ddof=1) / np.sqrt(np.maximum(n, 1)) if v.shape[0] > 1 else np.zeros(len(EXAMPLES))
            ax.errorbar(EXAMPLES, mean, sem, color=COLORS[k], marker='o', capsize=6, label=KINDS[k] + ' (nostro)')
            ax.plot(EXAMPLES, PAPER[key][k], color=COLORS[k], linestyle='--', alpha=0.45,
                    label=KINDS[k] + ' (paper, letto dal grafico)')
        # asterischi come nel paper: confronti tra tipi consecutivi e baseline vs NSD, per numero di esempi
        if key == 'avg':
            for e, n_ex in enumerate(EXAMPLES):
                for i, j, off in [(0, 1, 15), (1, 2, 35), (0, 2, 55)]:
                    subj = [s for s in subjects if s != 4]
                    a = mat[j, :, 0][:, [s - 1 for s in subj], e].ravel()
                    b = mat[i, :, 0][:, [s - 1 for s in subj], e].ravel()
                    if np.sum(~(np.isnan(a) | np.isnan(b))) < 2:
                        continue
                    _, p, _ = perm_test(a, b, n_resamples=10000)
                    ya, yb = np.nanmean(a), np.nanmean(b)
                    ax.plot([n_ex + off] * 2, [yb, ya], 'k:', linewidth=1)
                    if p <= 0.05:
                        ax.text(n_ex + off + 4, (ya + yb) / 2, stars(p), fontsize=7, rotation=90, va='center')
        ax.set_title(title)
        ax.set_xticks(EXAMPLES)
        ax.set_xlabel('Numero di esempi di addestramento (studente)')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    axes[0].set_ylabel('Correlazione media (predizione encoder)')
    axes[2].legend(fontsize=7, frameon=False, loc='lower right')
    fig.suptitle('Fig. 6(a) - riproduzione (test GOD, media della correlazione di Pearson per voxel; barre = SEM)')
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        path = os.path.join(out_dir, 'fig6a.' + ext)
        fig.savefig(path, dpi=150, bbox_inches='tight')
        print('salvato', path)


def summary(mat, avg_subjects):
    print('\n== Medie per pannello (statistica mean; ripetizioni x soggetti) ==')
    for title, subjects in [('media ' + str(avg_subjects), avg_subjects), ('soggetto 2', [2]), ('soggetto 3', [3])]:
        print(' ' + title)
        for k in range(len(KINDS)):
            v = panel_values(mat, k, [s for s in subjects if not (k == 1 and s == 4)])
            print('   %-18s ' % KINDS[k] + '  '.join('%4d: %.3f' % (n, m) for n, m in zip(EXAMPLES, np.nanmean(v, axis=0))))

    subj = [s for s in avg_subjects if s != 4]
    idx = [s - 1 for s in subj]
    base, god, nsd = (mat[k, :, 0][:, idx, :] for k in range(3))
    print('\n== Miglioramento relativo medio (soggetti %s) ==' % subj)
    for e, n in enumerate(EXAMPLES):
        b, g, s = np.nanmean(base[..., e]), np.nanmean(god[..., e]), np.nanmean(nsd[..., e])
        print('  %4d esempi: GOD vs base %+5.0f%%  |  NSD vs base %+5.0f%%  |  NSD vs GOD %+5.0f%%'
              % (n, 100 * (g / b - 1), 100 * (s / b - 1), 100 * (s / g - 1)))

    print('\n== Test aggregati come nel paper (ripetizioni x soggetti x n. esempi) ==')
    print('   paper: GOD > base  N=48, p<0.00001, d=4.703 | NSD > GOD  N=48, p<0.0001, d=3.143')
    for name, a, b in [('GOD > base', god, base), ('NSD > GOD', nsd, god), ('NSD > base', nsd, base)]:
        n, p, d = perm_test(a.ravel(), b.ravel())
        print('   %-11s N=%d, p=%.2g (%s), d=%.3f' % (name, n, p, stars(p), d))

    print('\n== Test per numero di esempi (ripetizioni x soggetti) ==')
    for e, n_ex in enumerate(EXAMPLES):
        parts = []
        for name, a, b in [('GOD>base', god, base), ('NSD>GOD', nsd, god)]:
            n, p, d = perm_test(a[..., e].ravel(), b[..., e].ravel())
            parts.append('%s N=%d p=%.2g %s d=%.2f' % (name, n, p, stars(p), d))
        print('  %4d esempi: %s' % (n_ex, ' | '.join(parts)))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--results-dir', required=True, help='cartella con i CSV di train_encoder.py')
    ap.add_argument('--out-dir', required=True, help='dove salvare matrice .npy e figure')
    ap.add_argument('--include-subj4', action='store_true',
                    help='includi il soggetto 4 nella media (gli autori lo escludono)')
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    mat, df = load_matrix(args.results_dir)
    avg_subjects = [1, 2, 3, 4, 5] if args.include_subj4 else [1, 2, 3, 5]
    print('CSV letti: %d | ripetizioni: %d' % (len(df), mat.shape[1]))
    report_missing(mat, avg_subjects)
    np.save(os.path.join(args.out_dir, 'encoders_GOD_corr_calc_mat.npy'), mat)
    df.to_csv(os.path.join(args.out_dir, 'fig6a_runs.csv'), index=False)
    summary(mat, avg_subjects)
    plot(mat, avg_subjects, args.out_dir)

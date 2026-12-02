"""
Fase C - riproduzione della Fig. 4 del paper (trasformazioni NSD <-> NSD, 56 coppie ordinate).

Legge i CSV scritti da train_transformation.py (uno per esecuzione, variabile B2B_RESULTS_DIR) e la
matrice della mappatura anatomica di analysis/fig4_anatomical.py, e produce:
  1. Fig. 4a: correlazione media sulle 56 coppie (barre = SEM sulle coppie) in funzione del numero di
     esempi NON condivisi (solo non condivisi + immagini esterne), con le linee di riferimento
     200 condivisi, 700 condivisi (trasformazioni ref=1, solo loss fMRI-fMRI) e mappatura anatomica;
  2. Fig. 4b: heatmap sorgente x target con 6400 non condivisi (+ le stesse per 200 e 700 condivisi,
     come la Fig. A3) e la differenza dalla heatmap del paper;
  3. i test del notebook degli autori (permutation test appaiato, unilaterale, 100000 permutazioni,
     statistica = media delle differenze, d di Cohen; N = 56 coppie) e le regressioni del testo del
     paper (correlazione ~ sorgente + target + condizione, N = 112).

Condizioni (riconosciute dai parametri scritti nei CSV):
    S200   ref=1, 200 condivisi            S700   ref=1, 700 condivisi
    NS<N>  ref=0, 0 condivisi, N non condivisi (N = 200, 700, 1600, 3200, 6400), con gli encoder base
           dei due soggetti addestrati sugli stessi N esempi non condivisi
La metrica e' quella della direzione 1->2 di ogni esecuzione (colonne mean, median, p75, p90).

Uso (ambiente con numpy, pandas, scipy>=1.8, matplotlib, ad es. crcns):
    python analysis/fig4.py --results-dir <CSV trasformazioni> --anatomical <.npy> --out-dir <uscita>
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd

SUBJECTS = list(range(1, 9))
STATS = ['mean', 'median', 'p75', 'p90']
NS = [200, 700, 1600, 3200, 6400]
CONDS = ['S200', 'S700'] + ['NS%d' % n for n in NS]
PAIRS = [(i, j) for i in SUBJECTS for j in SUBJECTS if i != j]

# Valori del paper LETTI A OCCHIO dalla Fig. 4a (+-0.005): solo riferimento visivo.
PAPER_4A = {'NS': [0.343, 0.395, 0.421, 0.435, 0.440], 'S200': 0.372, 'S700': 0.415, 'anat': 0.197}
# Valori del testo / degli output del notebook degli autori. ATTENZIONE: nel notebook i test usano i CSV
# "graph4_/graph6_" SENZA il prefisso "fsaverage_" (un'altra versione dei dati), la figura quelli con il
# prefisso: per questo i numeri del testo sono un po' piu' alti di quelli del grafico.
PAPER_TEXT = {'NS200': 0.3445, 'NS700': 0.4076, 'NS1600': 0.4350, 'NS3200': 0.447,
              'S200': 0.3851, 'S700': 0.4290, 'anat': 0.1968}
# Fig. 4b del paper (6400 non condivisi): righe = sorgente 1..8, colonne = target 1..8
PAPER_4B = np.array([
    [np.nan, .57, .43, .45, .51, .45, .41, .32],
    [.54, np.nan, .45, .46, .54, .43, .40, .31],
    [.51, .53, np.nan, .45, .55, .41, .40, .30],
    [.50, .53, .44, np.nan, .54, .43, .43, .28],
    [.48, .53, .44, .45, np.nan, .43, .39, .31],
    [.50, .52, .42, .43, .52, np.nan, .40, .31],
    [.51, .52, .43, .44, .51, .42, np.nan, .28],
    [.51, .52, .42, .44, .52, .43, .38, np.nan]])


def cond_of(r):
    """Condizione della Fig. 4 di una riga del CSV, None se l'esecuzione non appartiene alla figura."""
    if r.ref == 1 and r.exp_ns == 0 and r.exp_s in (200, 700) and r.exp_s_2 == r.exp_s:
        return 'S%d' % r.exp_s
    if r.ref == 0 and r.teacher == 0 and r.exp_s == 0 and r.exp_ns in NS and r.exp_ns_2 == r.exp_ns:
        return 'NS%d' % r.exp_ns
    return None


def load(results_dir):
    files = sorted(glob.glob(os.path.join(results_dir, '*.csv')))
    if not files:
        raise SystemExit('Nessun CSV in ' + results_dir)
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df = df[(df.s1_data == 1) & (df.s2_data == 1)].copy()
    df['cond'] = df.apply(cond_of, axis=1) if len(df) else None
    df = df[df.cond.notna()].copy()
    df['rep'] = df.run_tag.fillna('').astype(str).map(
        lambda t: int(re.search(r'(\d+)$', t).group(1)) if re.search(r'(\d+)$', t) else 1)
    n_rep = int(df.rep.max()) if len(df) else 1
    mat = np.full((len(CONDS), n_rep, len(STATS), 8, 8), np.nan)   # [cond, rip, stat, sorgente, target]
    rev = np.full((len(CONDS), n_rep, 8, 8), np.nan)               # direzione inversa (2->1), solo controllo
    for _, r in df.iterrows():
        c, rep, i, j = CONDS.index(r.cond), int(r.rep) - 1, int(r.s1) - 1, int(r.s2) - 1
        if not np.isnan(mat[c, rep, 0, i, j]):
            print('ATTENZIONE: doppione', r.cond, 'rip.', rep + 1, 'coppia', i + 1, '->', j + 1, "(tengo l'ultimo)")
        mat[c, rep, :, i, j] = [r[s] for s in STATS]
        if 'rev_mean' in r:
            rev[c, rep, j, i] = r.rev_mean          # l'esecuzione (i, j) addestra anche j -> i
    return mat, rev, df


def pair_vec(m):
    """Matrice (8, 8) -> vettore delle 56 coppie nell'ordine di PAIRS."""
    return np.array([m[i - 1, j - 1] for i, j in PAIRS])


def values(mat, cond, stat=0):
    """Vettore delle 56 coppie per una condizione (media sulle ripetizioni disponibili)."""
    with np.errstate(all='ignore'):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            return pair_vec(np.nanmean(mat[CONDS.index(cond), :, stat], axis=0))


def report_missing(mat, df):
    print('\n== Esecuzioni mancanti ==')
    tot = 0
    for c, name in enumerate(CONDS):
        for rep in range(mat.shape[1]):
            miss = [(i, j) for i, j in PAIRS if np.isnan(mat[c, rep, 0, i - 1, j - 1])]
            if miss:
                tot += len(miss)
                print('  %-7s rip. %d: %2d coppie mancanti %s' % (name, rep + 1, len(miss),
                      ' '.join('%d>%d' % p for p in miss[:12]) + (' ...' if len(miss) > 12 else '')))
    print('  nessuna' if tot == 0 else '  totale %d' % tot)
    if len(df) and 'n_train_1' in df:
        print('\n== Esempi effettivi, min-max sulle coppie (training sogg. 1 | training sogg. 2 | coppie fMRI-fMRI | test) ==')
        for name in CONDS:
            d = df[df.cond == name]
            if len(d):
                print('  %-7s %5d-%5d | %5d-%5d | %4d-%4d | %d-%d'
                      % (name, d.n_train_1.min(), d.n_train_1.max(), d.n_train_2.min(), d.n_train_2.max(),
                         d.n_pairs_1.min(), d.n_pairs_1.max(), d.n_test.min(), d.n_test.max()))


def perm_test(a, b, n_resamples=100000):
    """Come nel notebook degli autori: appaiato, unilaterale (a > b), statistica = media delle differenze."""
    from scipy.stats import permutation_test
    m = ~(np.isnan(a) | np.isnan(b))
    a, b = a[m], b[m]
    res = permutation_test((a, b), lambda x, y, axis: np.mean(x - y, axis=axis), vectorized=True,
                           n_resamples=n_resamples, alternative='greater', permutation_type='samples',
                           random_state=0)
    return len(a), a.mean(), a.std(ddof=1), b.mean(), b.std(ddof=1), res.pvalue, (a - b).mean() / (a - b).std(ddof=1)


def regression(a, b):
    """Regressione del testo del paper: y ~ 1 + condizione (a=1, b=0) + sorgente + target (effetti fissi).
    N = 2 x coppie. Restituisce N, coefficiente della condizione, SE, p (bilaterale), IC 95%."""
    from scipy.stats import t as tdist
    m = ~(np.isnan(a) | np.isnan(b))
    pairs = [p for p, k in zip(PAIRS, m) if k]
    y = np.concatenate([a[m], b[m]])
    cond = np.r_[np.ones(m.sum()), np.zeros(m.sum())]
    src = np.array([p[0] for p in pairs] * 2)
    tgt = np.array([p[1] for p in pairs] * 2)
    X = [np.ones_like(y), cond]
    X += [(src == s).astype(float) for s in SUBJECTS[1:]]        # 7 variabili indicatrici della sorgente
    X += [(tgt == s).astype(float) for s in SUBJECTS[1:]]        # 7 variabili indicatrici del target
    X = np.stack(X, 1)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = len(y) - np.linalg.matrix_rank(X)
    s2 = resid @ resid / dof
    se = np.sqrt(np.diag(s2 * np.linalg.pinv(X.T @ X)))
    p = 2 * tdist.sf(abs(beta[1] / se[1]), dof)
    half = tdist.ppf(0.975, dof) * se[1]
    return len(y), beta[1], se[1], p, (beta[1] - half, beta[1] + half)


def stars(p):
    return '***' if p <= 0.001 else '**' if p <= 0.01 else '*' if p <= 0.05 else 'n.s.'


def summary(mat, anat, rev):
    an = pair_vec(anat[0]) if anat is not None else None
    print('\n== Medie sulle coppie (statistica mean) | paper letto dalla Fig. 4a | testo/notebook ==')
    for c in CONDS:
        v = values(mat, c)
        n = int(np.sum(~np.isnan(v)))
        ref = PAPER_4A['NS'][NS.index(int(c[2:]))] if c.startswith('NS') else PAPER_4A[c]
        if n == 0:
            print('  %-7s nessun dato' % c); continue
        sd = np.nanstd(v, ddof=1) if n > 1 else np.nan
        print('  %-7s M=%.4f SD=%.4f SEM=%.4f (n=%2d) | ~%.3f | %s'
              % (c, np.nanmean(v), sd, sd / np.sqrt(n), n, ref, PAPER_TEXT.get(c, '-')))
    if an is not None:
        print('  %-7s M=%.4f SD=%.4f SEM=%.4f (n=%2d) | ~%.3f | %s'
              % ('anat', an.mean(), an.std(ddof=1), an.std(ddof=1) / np.sqrt(len(an)), len(an),
                 PAPER_4A['anat'], PAPER_TEXT['anat']))

    print('\n== Test del notebook degli autori (permutation test appaiato, unilaterale; N = coppie) ==')
    tests = [('NS200', 'anat', 'N=56 p=1e-05 d=2.48 (M 0.345 vs 0.197)'),
             ('NS700', 'S200', 'N=56 p=1e-05 d=1.62 (M 0.408 vs 0.385)'),
             ('NS1600', 'S700', 'N=56 p=5.9e-04 d=0.44 (M 0.435 vs 0.429)'),
             ('NS3200', 'S700', 'testo: M 0.447 vs 0.429'),
             ('NS6400', 'S700', '-'),
             ('NS200', 'S200', '-')]
    for a_name, b_name, paper in tests:
        a = values(mat, a_name)
        b = an if b_name == 'anat' else values(mat, b_name)
        if b is None or np.sum(~(np.isnan(a) | np.isnan(b))) < 3:
            print('  %-6s > %-5s dati insufficienti' % (a_name, b_name)); continue
        n, ma, sa, mb, sb, p, d = perm_test(a, b)
        print('  %-6s > %-5s N=%d  M %.4f (SD %.4f) vs %.4f (SD %.4f)  p=%.2g %-4s d=%.3f  | autori: %s'
              % (a_name, b_name, n, ma, sa, mb, sb, p, stars(p), d, paper))

    print('\n== Regressioni del testo del paper (correlazione ~ condizione + sorgente + target) ==')
    regs = [('NS200', 'anat', 'N=112, b=0.14, SE=0.007, p<1e-20, IC [0.135, 0.161]'),
            ('NS700', 'S200', 'b=0.022, SE=0.003, p<1e-10, IC [0.017, 0.028]'),
            ('NS3200', 'S700', 'N=112, b=0.189 (refuso? con IC [0.013, 0.025]), SE=0.003, p<1e-8')]
    for a_name, b_name, paper in regs:
        a = values(mat, a_name)
        b = an if b_name == 'anat' else values(mat, b_name)
        if b is None or np.sum(~(np.isnan(a) | np.isnan(b))) < 10:
            print('  %-6s vs %-5s dati insufficienti' % (a_name, b_name)); continue
        n, coef, se, p, ci = regression(a, b)
        print('  %-6s vs %-5s N=%d, b=%.4f, SE=%.4f, p=%.2g, IC [%.3f, %.3f]  | paper: %s'
              % (a_name, b_name, n, coef, se, p, ci[0], ci[1], paper))

    m64 = mean_matrix(mat, 'NS6400')
    k = ~np.isnan(m64) & ~np.isnan(PAPER_4B)
    if k.sum() >= 10:
        dd = (m64 - PAPER_4B)[k]
        print('\n== Fig. 4b (NS6400) vs paper: diff media %+.3f, |diff| media %.3f, |diff| max %.3f, '
              'corr tra le matrici %.3f ==' % (dd.mean(), np.abs(dd).mean(), np.abs(dd).max(),
                                               np.corrcoef(m64[k], PAPER_4B[k])[0, 1]))
        for name, ax in [('media per sorgente (righe) ', 1), ('media per target (colonne)', 0)]:
            print('  %s nostro: %s' % (name, ' '.join('%.3f' % x for x in np.nanmean(m64, axis=ax))))
            print('  %s paper : %s' % (' ' * len(name), ' '.join('%.3f' % x for x in np.nanmean(PAPER_4B, axis=ax))))

    print("\n== Controllo: direzione inversa (2->1 dell'esecuzione j,i) vs diretta (1->2 dell'esecuzione i,j) ==")
    for c in CONDS:
        d = pair_vec(mean_matrix(mat, c))
        with np.errstate(all='ignore'):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                r = pair_vec(np.nanmean(rev[CONDS.index(c)], axis=0))
        k = ~(np.isnan(d) | np.isnan(r))
        if k.sum() >= 3:
            print('  %-7s n=%2d  diretta %.4f, inversa %.4f, diff media %+.4f, corr %.3f'
                  % (c, k.sum(), d[k].mean(), r[k].mean(), (r[k] - d[k]).mean(), np.corrcoef(d[k], r[k])[0, 1]))


def mean_matrix(mat, cond):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmean(mat[CONDS.index(cond), :, 0], axis=0)


def _plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return matplotlib, plt


def plot_4a(mat, anat, out_dir):
    matplotlib, plt = _plt()

    def ms(v):
        v = v[~np.isnan(v)]
        if len(v) == 0:
            return np.nan, np.nan
        return v.mean(), (v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0)

    fig, ax = plt.subplots(figsize=(7, 5.5), facecolor='w')
    xmax = NS[-1]
    for c, lab, col, dx in [('S200', '200 condivisi', 'C0', -90), ('S700', '700 condivisi', 'g', -45)]:
        m, e = ms(values(mat, c))
        ax.plot([dx, xmax], [PAPER_4A[c]] * 2, color=col, linestyle='--', alpha=0.35)
        if np.isnan(m):
            continue
        ax.errorbar([dx], [m], [e], color=col, marker='o', capsize=6, label=lab + ' (nostro)')
        ax.plot([dx, xmax], [m, m], color=col, linestyle=':')
    if anat is not None:
        m, e = ms(pair_vec(anat[0]))
        ax.errorbar([0], [m], [e], color='c', marker='o', capsize=6, label='mappatura anatomica (nostro)')
        ax.plot([0, xmax], [m, m], color='c', linestyle=':')
    ax.plot([0, xmax], [PAPER_4A['anat']] * 2, color='c', linestyle='--', alpha=0.35)
    ns_m = [ms(values(mat, 'NS%d' % n)) for n in NS]
    ax.errorbar(NS, [x[0] for x in ns_m], [x[1] for x in ns_m], color='r', marker='o', capsize=6,
                label='solo non condivisi + esterne (nostro)')
    ax.plot(NS, PAPER_4A['NS'], color='r', linestyle='--', alpha=0.35,
            label='paper (tratteggio chiaro, letto dal grafico)')
    ax.set_xticks(NS)
    ax.set_xlabel('Numero di esempi fMRI NON condivisi')
    ax.set_ylabel('Correlazione di Pearson media sulle fMRI di test')
    ax.set_title('Fig. 4(a) - riproduzione (media sulle coppie NSD, barre = SEM)')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(fontsize=8, frameon=False, loc='center right')
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        p = os.path.join(out_dir, 'fig4a.' + ext)
        fig.savefig(p, dpi=150, bbox_inches='tight')
    print('salvato', os.path.join(out_dir, 'fig4a.png'))
    plt.close(fig)


def heatmap(m, title, path, diff=False):
    matplotlib, plt = _plt()
    name = 'seismic' if diff else 'Greens'
    try:
        cmap = matplotlib.colormaps[name].copy()
    except AttributeError:                      # matplotlib < 3.5
        cmap = plt.get_cmap(name)
    cmap.set_bad('black', 1.)
    vmax = np.nanmax(np.abs(m)) * 1.2 if diff else 1
    fig, ax = plt.subplots(figsize=(6.2, 5.2), facecolor='w')
    im = ax.imshow(np.ma.masked_invalid(m), cmap=cmap, origin='lower', vmin=-vmax if diff else 0, vmax=vmax)
    for i in range(8):
        for j in range(8):
            if not np.isnan(m[i, j]):
                ax.text(j, i, ('%+.2f' if diff else '%.2f') % m[i, j], ha='center', va='center', fontsize=8)
    ax.set_xticks(range(8)); ax.set_xticklabels(SUBJECTS)
    ax.set_yticks(range(8)); ax.set_yticklabels(SUBJECTS)
    ax.set_xlabel('soggetto target')
    ax.set_ylabel('soggetto sorgente')
    ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="r di Pearson" + (' (differenza)' if diff else ''))
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(path + '.' + ext, dpi=150, bbox_inches='tight')
    print('salvato', path + '.png')
    plt.close(fig)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--results-dir', required=True, help='cartella con i CSV di train_transformation.py')
    ap.add_argument('--anatomical', default=None, help='transf_anatomical_NSD_fsaverage_corr_calc_mat.npy')
    ap.add_argument('--out-dir', required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    mat, rev, df = load(args.results_dir)
    anat = np.load(args.anatomical) if args.anatomical and os.path.exists(args.anatomical) else None
    if anat is None:
        print('ATTENZIONE: matrice anatomica non trovata: linea ciano e test relativi saltati')
    print('CSV letti (condizioni della Fig. 4): %d | ripetizioni: %d' % (len(df), mat.shape[1]))
    report_missing(mat, df)
    np.save(os.path.join(args.out_dir, 'transf_NSD_fsaverage_corr_calc_mat.npy'), mat)
    df.to_csv(os.path.join(args.out_dir, 'fig4_runs.csv'), index=False)
    summary(mat, anat, rev)
    plot_4a(mat, anat, args.out_dir)
    for c in ('NS6400', 'S200', 'S700'):
        m = mean_matrix(mat, c)
        if np.sum(~np.isnan(m)):
            heatmap(m, 'Fig. 4b - %s (nostro)' % c, os.path.join(args.out_dir, 'fig4b_heatmap_%s' % c))
    m64 = mean_matrix(mat, 'NS6400')
    if np.sum(~np.isnan(m64)):
        heatmap(m64 - PAPER_4B, 'NS6400: nostro - paper', os.path.join(args.out_dir, 'fig4b_diff_vs_paper'), diff=True)

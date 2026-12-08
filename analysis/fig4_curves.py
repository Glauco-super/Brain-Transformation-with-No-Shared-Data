"""
Fase C - diagnostica della Fig. 4: curve di apprendimento delle trasformazioni lette dai log dei job.

train_transformation.py stampa a ogni epoca (EpochProgressPrinter) la loss di ogni componente, sul training
e sulla "validazione". La validazione e' fatta sulle immagini condivise di TEST: la componente
rec_FMRI_2_from_FMRI_1 in validazione e' quindi l'errore quadratico tra T12(fMRI vera di s1) e fMRI vera di
s2 sul test, cioe' la stessa cosa che la Fig. 4 misura con la correlazione. Serve a capire se una condizione
e' ancora in miglioramento quando l'addestramento finisce (sotto-addestrata) o se e' ferma (al suo limite).

Per ogni condizione stampa la media sulle esecuzioni di:
  - val rec_FMRI_2_from_FMRI_1 a epoche scelte (il learning rate scende di 10 volte dopo l'epoca 20);
  - il calo relativo tra le epoche 15 e 20 (prima del cambio di learning rate) e tra 25 e 30;
  - i passi per epoca (se stampati) e la correlazione finale sul test.

Uso (qualunque ambiente con Python 3, solo libreria standard):
    python analysis/fig4_curves.py ~/projects/b2b_jobs/job_logs/fig4tr_*.out
"""
import re
import sys
from collections import defaultdict

KEY = 'rec_FMRI_2_from_FMRI_1'
SHOW = [1, 5, 10, 15, 20, 21, 25, 30]

re_start = re.compile(r'^== (\S+) (\d+)->(\d+): inizio')
re_end = re.compile(r'^== (\S+) (\d+)->(\d+): fine, exit (\d+)')
re_epoch = re.compile(r'^Epoch (\d+)/(\d+)')
re_comp = re.compile(r'^\s+(\S+)\s+train (\S+) \| val (\S+)')
re_corr = re.compile(r'^test corr mean = (\S+)')
re_steps = re.compile(r'^passi per epoca: (\d+)')


def parse(files):
    runs = {}                                   # (cond, s1, s2) -> dict, tiene l'ultima esecuzione riuscita
    for fn in files:
        cur = None
        for line in open(fn, errors='replace'):
            m = re_start.match(line)
            if m:
                cur = dict(cond=m.group(1), pair=(int(m.group(2)), int(m.group(3))), val={}, tr={}, corr=None,
                           steps=None, ep=0)
                continue
            if cur is None:
                continue
            m = re_epoch.match(line)
            if m:
                cur['ep'] = int(m.group(1)); continue
            m = re_steps.match(line)
            if m:
                cur['steps'] = int(m.group(1)); continue
            m = re_comp.match(line)
            if m and KEY in m.group(1) and cur['ep']:
                cur['tr'][cur['ep']] = float(m.group(2)); cur['val'][cur['ep']] = float(m.group(3)); continue
            m = re_corr.match(line)
            if m and cur['corr'] is None:          # la prima e' la direzione 1->2
                cur['corr'] = float(m.group(1)); continue
            m = re_end.match(line)
            if m:
                if m.group(4) == '0' and cur['val']:
                    runs[(cur['cond'], cur['pair'])] = cur
                cur = None
    return runs


def main(files):
    runs = parse(files)
    by = defaultdict(list)
    for (cond, _), r in runs.items():
        by[cond].append(r)
    order = ['S200', 'S700', 'NS200', 'NS700', 'NS1600', 'NS3200', 'NS6400']
    print('Esecuzioni riuscite lette: %d' % len(runs))
    print('\nval %s (errore quadratico sul TEST; media sulle esecuzioni)' % KEY)
    print('%-7s %4s %6s ' % ('cond', 'n', 'passi') + ' '.join('ep%-5d' % e for e in SHOW)
          + '  calo15-20  calo25-30  corr test')
    for c in order + sorted(set(by) - set(order)):
        rs = by.get(c, [])
        if not rs:
            continue
        def mean_at(e):
            v = [r['val'][e] for r in rs if e in r['val']]
            return sum(v) / len(v) if v else float('nan')
        vals = [mean_at(e) for e in SHOW]
        d1 = (mean_at(15) - mean_at(20)) / mean_at(15) * 100
        d2 = (mean_at(25) - mean_at(30)) / mean_at(25) * 100
        steps = sorted({r['steps'] for r in rs if r['steps']})
        corr = [r['corr'] for r in rs if r['corr'] is not None]
        print('%-7s %4d %6s ' % (c, len(rs), ','.join(map(str, steps)) or '?')
              + ' '.join('%.4f' % v for v in vals)
              + '  %8.2f%%  %8.2f%%  %.4f' % (d1, d2, sum(corr) / len(corr) if corr else float('nan')))
    print('\nLettura: un calo15-20 grande (es. > 2-3%) vuol dire che la loss sul test stava ancora scendendo quando'
          '\nil learning rate e\' stato ridotto: la condizione e\' probabilmente sotto-addestrata.')


if __name__ == '__main__':
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])

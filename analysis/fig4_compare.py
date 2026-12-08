"""
Fase C - diagnostica della Fig. 4: confronto tra le esecuzioni originali e una variante (es. piu' passi
per epoca, B2B_STEPS_PER_EPOCH), sulle stesse coppie e condizioni.

Per ogni condizione presente nella variante: media della correlazione 1->2 originale e variante sulle coppie
in comune, differenza media appaiata. Poi, solo sulle coppie in comune, il confronto chiave del paper:
"solo non condivisi" contro 700 condivisi (S700), sia con le esecuzioni originali sia con la variante
(per S700 si usa la variante se c'e', altrimenti l'originale).

Uso (ambiente con numpy e pandas, ad es. crcns):
    python analysis/fig4_compare.py --base <CSV originali> --variant <CSV variante>
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd


def cond_of(r):
    if r.ref == 1 and r.exp_ns == 0:
        return 'S%d' % r.exp_s
    if r.ref == 0 and r.exp_s == 0:
        return 'NS%d' % r.exp_ns
    return None


def load(d):
    df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(d, '*.csv')))], ignore_index=True)
    df['cond'] = df.apply(cond_of, axis=1)
    return {(r.cond, int(r.s1), int(r.s2)): r for _, r in df.iterrows() if r.cond}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True)
    ap.add_argument('--variant', required=True)
    a = ap.parse_args()
    B, V = load(a.base), load(a.variant)
    conds = sorted({k[0] for k in V}, key=lambda c: (c[0] != 'S', int(c.lstrip('NS'))))
    print('== Variante vs originale, stesse coppie (correlazione media 1->2 sul test) ==')
    for c in conds:
        ks = [k for k in V if k[0] == c and k in B]
        if not ks:
            continue
        b = np.array([B[k]['mean'] for k in ks]); v = np.array([V[k]['mean'] for k in ks])
        st = sorted({int(V[k]['steps_per_epoch']) for k in ks if 'steps_per_epoch' in V[k]})
        print('  %-7s n=%2d  originale %.4f  variante %.4f  diff %+.4f (SD %.4f)  passi/epoca variante %s'
              % (c, len(ks), b.mean(), v.mean(), (v - b).mean(), (v - b).std(ddof=1) if len(ks) > 1 else 0, st))

    print('\n== Solo non condivisi vs 700 condivisi (stesse coppie) ==')
    for c in [c for c in conds if c.startswith('NS')]:
        ks = [k for k in V if k[0] == c and ('S700',) + k[1:] in B]
        if not ks:
            continue
        s700_b = np.array([B[('S700',) + k[1:]]['mean'] for k in ks])
        s700_v = np.array([V.get(('S700',) + k[1:], B[('S700',) + k[1:]])['mean'] for k in ks])
        ns_b = np.array([B[k]['mean'] if k in B else np.nan for k in ks]); ns_v = np.array([V[k]['mean'] for k in ks])
        print('  %-7s n=%2d  originale: NS-S700 %+.4f (NS > S700 in %d/%d coppie) | variante: NS-S700 %+.4f (%d/%d)'
              % (c, len(ks), np.nanmean(ns_b - s700_b), int(np.nansum(ns_b > s700_b)), len(ks),
                 (ns_v - s700_v).mean(), int((ns_v > s700_v).sum()), len(ks)))


if __name__ == '__main__':
    main()

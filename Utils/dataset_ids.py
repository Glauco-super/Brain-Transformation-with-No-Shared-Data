"""
Indici dei dataset usati negli argomenti degli script (subject_student_1_data, subject_student_2_data,
teacher_subject_data) e funzioni che ne dipendono.

  0 = GOD (ImageNet, Kamitani)    1 = NSD    2 = LAION-fMRI (aggiunto per la fase 2)

Nel codice originale c'erano solo 0 e 1 e i controlli erano scritti come `data == 1`. LAION ha lo stesso
formato di file di NSD (preproc/build_laion_data.py) e segue gli stessi percorsi del codice: dove il codice
distingueva NSD da GOD ora usa nsd_like(data), che e' vero per NSD e LAION.

Nomi dei pesi: NSD aggiunge '_NSD' (come nell'originale); LAION aggiunge '_LAION-<split>' (es. '_LAION-tau'),
cosi' gli esperimenti fatti con split diversi (B2B_LAION_SPLIT) restano distinguibili e non si sovrascrivono.
"""
GOD, NSD, LAION = 0, 1, 2
_NAMES = {GOD: 'GOD', NSD: 'NSD', LAION: 'LAION'}
_ENC_DIRS = {GOD: 'GOD_encoders', NSD: 'NSD_encoders', LAION: 'LAION_encoders'}


def _check(d):
    d = int(d)
    if d not in _NAMES:
        raise ValueError('indice di dataset non valido: %r (0 = GOD, 1 = NSD, 2 = LAION)' % (d,))
    return d


def nsd_like(d):
    """Vero per i dataset con il formato e il trattamento di NSD (NSD e LAION)."""
    return _check(d) in (NSD, LAION)


def laion_split():
    from Utils.params.param_paths import LAION_SPLIT
    return LAION_SPLIT


def dataset_name(d):
    d = _check(d)
    return 'LAION (split %s)' % laion_split() if d == LAION else _NAMES[d]


def weights_tag(d):
    """Parte del nome dei file di pesi che identifica il dataset ('' per GOD, come nell'originale)."""
    d = _check(d)
    if d == GOD:
        return ''
    if d == NSD:
        return '_NSD'
    return '_LAION-' + laion_split()


def encoders_kind(d):
    """Sottocartella dei pesi degli encoder del dataset ('GOD_encoders', 'NSD_encoders', 'LAION_encoders')."""
    return _ENC_DIRS[_check(d)]


def laion_order_seed():
    """Seed della permutazione fissa degli esempi di addestramento LAION (None = ordine di label)."""
    from Utils.params.param_paths import LAION_ORDER_SEED
    v = str(LAION_ORDER_SEED).strip().lower()
    return None if v in ('none', 'label', 'off') else int(v)


def laion_fixed_permutation(n, seed):
    """Permutazione di n elementi con RandomState legacy (stabile tra versioni di NumPy: la stessa
    permutazione si puo' ricostruire fuori dal codice di addestramento, es. tools/laion_ceiling.py)."""
    import numpy as np
    return np.random.RandomState(seed).permutation(n)


def laion_split_used(*datasets):
    """Split LAION usato dall'esecuzione ('' se nessun dataset e' LAION): colonna dei CSV dei risultati."""
    return laion_split() if any(_check(d) == LAION for d in datasets) else ''


def check_supported(d1, d2):
    """Coppie di soggetti supportate. NSD <-> LAION non lo e' ancora: i due dataset hanno id di immagine
    diversi, quindi l'appaiamento per label del codice (Split_data_new) darebbe coppie sbagliate, e la
    valutazione richiede la corrispondenza delle 240 immagini NSD di LAION con gli id NSD."""
    a, b = _check(d1), _check(d2)
    if {a, b} == {NSD, LAION}:
        raise NotImplementedError('coppia NSD <-> LAION non ancora supportata (id di immagine diversi; '
                                  'serve la corrispondenza delle 240 immagini NSD di LAION)')


def load_nsd_like(subject, d):
    """Carica i dati di un soggetto NSD o LAION (stesso formato di uscita di Load_NSD_data)."""
    d = _check(d)
    if d == NSD:
        from Utils.NSD_load_utils import Load_NSD_data
        return Load_NSD_data(subject)
    if d == LAION:
        from Utils.LAION_load_utils import Load_LAION_data
        return Load_LAION_data(subject)
    raise ValueError('load_nsd_like: GOD non ha il formato NSD')

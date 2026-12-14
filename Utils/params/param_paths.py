# Percorsi dei dati esterni usati dal codice.
# Nel codice originale erano scritti fissi e puntavano al server degli autori
# (/net/mraid11/...). Qui sono raccolti in un unico posto, con i percorsi
# sul cluster HPC ReGAInS.

import os

_SCRATCH = '/scratch_share/islab/glauco.rinaldi/datasets'

# Cartella delle immagini "esterne" (senza fMRI) usate nella parte
# auto-supervisionata dell'addestramento. Struttura attesa, come nell'originale:
# una sottocartella per classe ImageNet, con nome che inizia per 'n'.
# Creata con preproc/extract_imagenet_subset.py.
EXT_IMAGES_DIR = _SCRATCH + '/imagenet_ext_50pc'

# Lista delle immagini di test di GOD (nel codice viene solo letta, non usata).
GOD_TEST_CSV = _SCRATCH + '/GOD_Ho2022/images/image_test_id.csv'

# File in cui il generatore salva l'elenco delle immagini esterne scelte.
EXT_FILES_CACHE = _SCRATCH + '/ext_images_files.pkl'

# Fattori di normalizzazione delle immagini (img_norm.npz) usati solo dalle
# loss mae()/mse() su immagini in Utils/image_loss.py. Il file originale non
# e' distribuito dagli autori: None = non disponibile.
IMG_NORM_FILE = None

# ---------------------------------------------------------------------------
# Dati preprocessati letti dal codice di addestramento.
# Nel codice originale erano in data/Processed_data/{GOD,NSD}/ (file della demo degli
# autori). Qui i valori predefiniti puntano ai PROPRI dati, ricostruiti dai dataset
# scaricati e validati contro la demo (preproc/build_god_images.py, preproc/build_nsd_data.py).
# Ogni percorso si puo' sovrascrivere per una singola esecuzione con una variabile
# d'ambiente, ad es. per tornare ai file della demo:
#   B2B_GOD_FMRI_DIR=data/Processed_data/GOD
#   B2B_GOD_IMAGES=data/Processed_data/GOD/images_112.npz
#   B2B_GOD_EXT_TEST=data/Processed_data/GOD/ext_images_test_112.npz
#   B2B_NSD_DIR=data/Processed_data/NSD
# ---------------------------------------------------------------------------
_PROCESSED = '/scratch_share/islab/glauco.rinaldi/processed'


def _env(name, default):
    v = os.environ.get(name, '').strip()
    return v if v else default


# GOD fMRI: file sub-0{s}_NaturalImage{Training,Test}.h5 di Ho et al. 2022, usati cosi' come
# sono (identici a quelli della demo, verificato con md5).
GOD_FMRI_DIR = _env('B2B_GOD_FMRI_DIR', _SCRATCH + '/GOD_Ho2022')

# GOD immagini stimolo 112x112 (chiavi train_images, test_images), dalle 500x500 di Kamitani Lab.
GOD_IMAGES_NPZ = _env('B2B_GOD_IMAGES', _PROCESSED + '/GOD/images_112.npz')

# ext_images_test_112.npz della demo: caricato da get_data_newK ma mai usato nell'addestramento.
# None = non caricato (la funzione restituisce None al suo posto).
GOD_EXT_TEST_NPZ = _env('B2B_GOD_EXT_TEST', None)

# NSD: cartella con i .pt di tutti i soggetti (FMRI_ordered_10k_..., maschere, ...).
NSD_DATA_DIR = os.path.join(_env('B2B_NSD_DIR', _PROCESSED + '/NSD'), '')   # con '/' finale

# LAION-fMRI (dataset 2, fase 2): cartella dei .pt costruiti da preproc/build_laion_data.py (formato NSD,
# voxel nativi T1w 1.8 mm) e split da usare, cioe' la sottocartella splits/<split>/ con le maschere:
#   B2B_LAION_DIR     cartella dei dati (predefinita: processed/LAION/T1w)
#   B2B_LAION_SPLIT   'tau' (split ufficiale del pacchetto, predefinito) o 'random' (split casuale globale)
# Lo split entra nel nome dei pesi ('_LAION-tau', '_LAION-random'): vedi Utils/dataset_ids.py.
LAION_DATA_DIR = os.path.join(_env('B2B_LAION_DIR', _PROCESSED + '/LAION/T1w'), '')
LAION_SPLIT = _env('B2B_LAION_SPLIT', 'tau')
LAION_FUNC_TYPE = 'T1w1pt8'                  # nei nomi dei file, al posto di 'fsaverage' di NSD
LAION_PROC_TYPE = 'betas_glmsingle_typed'    # beta GLMsingle TYPED (FITHRF_GLMDENOISE_RR) di LAION
# Ordine degli esempi di addestramento LAION prima dei tagli [:exp_ns] / [:exp_s] (train_utils.load_data_and_encoders).
# Le righe sono in ordine di label (= riga del metadata), che in LAION e' raggruppato per sorgente: i primi
# 1600 unici e le prime 400 condivise sono tutti LAION, THINGSplus/THINGS stanno in fondo. Con un intero si
# applica una permutazione casuale FISSA (stessa in tutte le esecuzioni, indipendente da B2B_SEED), come per
# gli id NSD che sono gia' in ordine casuale; 'none' = ordine di label (comportamento del codice originale).
#   B2B_LAION_ORDER_SEED   intero (predefinito 0) o 'none'
LAION_ORDER_SEED = _env('B2B_LAION_ORDER_SEED', '0')

# ---------------------------------------------------------------------------
# Modelli (pesi .hdf5). Nel codice originale tutto stava in data/GOD_encoders,
# data/NSD_encoders e data/Transformations. Qui si separano:
#   MODELS_IN_DIR   da dove si LEGGONO gli encoder gia' addestrati: insegnanti in
#                   train_encoder.py, encoder dei due soggetti in train_transformation.py;
#   MODELS_OUT_DIR  dove si SCRIVONO i pesi addestrati dall'esecuzione (encoder studenti,
#                   trasformazioni).
# Ognuna contiene le sottocartelle GOD_encoders/, NSD_encoders/, LAION_encoders/, Transformations/.
# Organizzazione prevista in MODELS_DIR:
#   base/        encoder di partenza (fase A, senza insegnante), copiati anche in home
#   fig6a/, fig4/, ...   una cartella per esperimento (B2B_MODELS_OUT=.../<esperimento>)
# Per addestrare gli encoder base: B2B_MODELS_OUT=<MODELS_DIR>/base.
# ---------------------------------------------------------------------------
MODELS_DIR = '/scratch_share/islab/glauco.rinaldi/models'

# Log di TensorBoard (event file con grafo e curve di loss). Nell'originale finivano in ./logs dentro
# il repository, cioe' in home: con molte esecuzioni hanno esaurito la quota di 50 GB (01/12/2026).
# Contenuto: grafo del modello (~85 MB per esecuzione) e loss per epoca, gia' stampate nei .out.
# Disattivato di default; per riattivarlo: B2B_TB_DIR=<cartella>, ad es.
#   B2B_TB_DIR=/scratch_share/islab/glauco.rinaldi/tensorboard
TENSORBOARD_DIR = _env('B2B_TB_DIR', 'off')
if TENSORBOARD_DIR.lower() in ('off', 'none', '0'):
    TENSORBOARD_DIR = None
MODELS_IN_DIR = _env('B2B_MODELS_IN', MODELS_DIR + '/base')
MODELS_OUT_DIR = _env('B2B_MODELS_OUT', MODELS_DIR + '/altri')


def model_dir(root, kind):
    """Cartella dei pesi di un tipo ('GOD_encoders', 'NSD_encoders', 'Transformations'), con '/' finale."""
    return os.path.join(root, kind, '')

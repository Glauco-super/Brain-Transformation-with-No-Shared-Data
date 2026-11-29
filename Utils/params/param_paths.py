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

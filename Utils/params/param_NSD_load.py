# Load Data parameters


# func_type = 'func1pt8mm' 
# Spazio dei dati NSD: 'fsaverage' (predefinito, come la demo) o 'func1pt8mm' (spazio nativo, volume 1,8 mm).
# Sovrascrivibile con la variabile d'ambiente B2B_NSD_FUNC_TYPE (i nomi dei file .pt lo contengono).
import os as _os
func_type = _os.environ.get('B2B_NSD_FUNC_TYPE', '').strip() or 'fsaverage'
processing_type = 'betas_fithrf_GLMdenoise_RR'
NCSNR_tresh = 0.4
# Cartella dei .pt NSD: configurabile in Utils/params/param_paths.py (variabile B2B_NSD_DIR)
from Utils.params.param_paths import NSD_DATA_DIR
save_dir = NSD_DATA_DIR
roi_dir = '/home/navvew/data/NSD/nsddata/ppdata/'
Image_Net_folder_dir = '/home/navvew/data/ImageNet_images'





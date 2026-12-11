import os
from tables import test
from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
import logging
logging.getLogger('tensorflow').setLevel(logging.ERROR)
import tensorflow as tf
tf.get_logger().setLevel(logging.ERROR)

if __name__ == '__main__':
    import sys
    os.environ["CUDA_VISIBLE_DEVICES"] =  sys.argv[1]
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
    # Seed (Python, NumPy, TensorFlow): valori in Utils/params/param_seeds.py,
    # sovrascrivibili con le variabili d'ambiente B2B_SEED e B2B_DETERMINISTIC.
    from Utils.seeds import set_seeds
    set_seeds()
    from datetime import datetime
    from keras.callbacks import LearningRateScheduler, TensorBoard
    from Utils.image_loss import *
    from Utils.batch_generator import *
    from Utils.callbacks import *
    from Models.Augm_Model import encoder_2_subj_NSD
    # from bdpy.distcomp import DistComp
    from time import time
    from Utils.params.training_params_transf import *
    from Utils.train_utils import *
    

    subject_1 = eval(sys.argv[2]) # subject 1 number
    subject_student_1_data = eval(sys.argv[3]) # Subject 1 data type : 0- ImageNet dataset,  1 - NSD, 2 - LAION
    subject_2 = eval(sys.argv[4]) 
    subject_student_2_data = eval(sys.argv[5])
    teacher_subject = eval(sys.argv[6]) # 0 no SS, else SS with which subject
    teacher_subject_data = eval(sys.argv[7]) # Subject data: 0- ImageNet dataset,  1 - NSD, 2 - LAION
    ref = eval(sys.argv[8]) # 0 - using SS (Self Supervised), 1- refrence, not using SS
    exp_array_s = [eval(sys.argv[9])] # shared example number
    exp_array_ns = [eval(sys.argv[10])] # non-shared example number
    exp_array_s_2 = [eval(sys.argv[11])] 
    exp_array_ns_2 = [eval(sys.argv[12])] 

    Voxel_to_choose,num_n_1,num_n_2,l2_reg_dct_1,l2_reg_dct_2,exp_array_s,exp_array_ns,exp_array_s_2,exp_array_ns_2,exp_teacher_s,exp_teacher_ns,\
            scale_1, scale_2,param_loss_weights,extra_save,exp_s,exp_ns,exp_t_s,exp_t_ns,exp_t,exp_s_2,exp_ns_2,l2_reg_1,l2_reg_2,extra_teacher,extra_teacher_1,extra_teacher_2,ablation_text,\
            encoder_weights_1,extra_subj_1,encoder_weights_2,extra_subj_2,transf_weights_1_to_2,\
    transf_weights_2_to_1  = prepare_all_params(encoder_transf_run,share_non_share_param,exp_array_s,exp_array_ns,exp_array_s_2,exp_array_ns_2,\
                                                exp_teacher_s_ns, subject_student_1_data,subject_student_2_data,teacher_subject_data,ref,subject_1,subject_2,teacher_subject)

    # Ripetizioni: se la variabile d'ambiente B2B_RUN_TAG e' impostata (es. rep1), viene aggiunta
    # al nome dei file dei pesi salvati, cosi' esecuzioni ripetute non si sovrascrivono.
    # I pesi degli encoder (solo letti) non vengono toccati.
    run_tag = os.environ.get('B2B_RUN_TAG', '')
    if run_tag:
        transf_weights_1_to_2 = transf_weights_1_to_2.replace('.hdf5', '_' + run_tag + '.hdf5')
        # La direzione inversa ha nel nome '_rev': altrimenti l'esecuzione (s1, s2) salverebbe la sua
        # trasformazione s2->s1 nello STESSO file in cui l'esecuzione (s2, s1) salva la sua s2->s1 diretta.
        # Con due job in parallelo questo causava "unable to lock file" (h5py) e, comunque, la
        # sovrascrittura reciproca dei pesi. Le metriche (CSV) non ne erano toccate.
        transf_weights_2_to_1 = transf_weights_2_to_1.replace('.hdf5', '_' + run_tag + '_rev.hdf5')
        print('run tag: ' + run_tag)

    from Utils.dataset_ids import dataset_name
    dataset_1 = dataset_name(subject_student_1_data)   # GOD, NSD o 'LAION (split <B2B_LAION_SPLIT>)'
    dataset_2 = dataset_name(subject_student_2_data)
    print('Training Transformation from Subject ' +str(subject_1) +',Dataset ' + str(dataset_1) + ', shared_examples=' + str(exp_s) + ', nonshared_examples='+str(exp_ns))
    print('Training Transformation to Subject ' +str(subject_2) +',Dataset ' + str(dataset_2) + ', shared_examples=' + str(exp_s_2) + ', nonshared_examples='+str(exp_ns_2))
    if (ref == 0):
        if(teacher_subject!=0):
            extra_tmp = extra_teacher.split('_exp')[0][1:]
        else:
            extra_tmp = ''
        print('Exploiting Data using Encoders ' + extra_tmp)
    # File degli encoder che load_data_and_encoders carichera' (congelati): '_ref' = baseline,
    # '_with_subj...' = encoder addestrato con un insegnante.
    # Con ref=1 load_data_and_encoders NON carica alcun peso: gli encoder restano inizializzati a caso.
    if(ref == 0):
        print('encoder soggetto 1 (caricato): ' + str(encoder_weights_1))
        print('encoder soggetto 2 (caricato): ' + str(encoder_weights_2))
    else:
        print('encoder: nessun peso caricato (ref=1), encoder inizializzati a caso')

    # Load subjects data
    print("loading data and encoders...")
    train_FMRI_1_s,train_FMRI_2_s,NUM_VOXELS_1,NUM_VOXELS_2,encoder_model_1,encoder_model_2,train_images_1, train_FMRI_1, train_images_2,\
    train_FMRI_2,train_images_1_s, train_FMRI_1_s, train_images_2_s, train_FMRI_2_s,test_images_1, test_FMRI_1, test_images_2, test_FMRI_2,\
    test_images_1_s, test_FMRI_1_s, test_images_2_s, test_FMRI_2_s = load_data_and_encoders(encoder_transf_run,subject_student_1_data,subject_student_2_data,teacher_subject_data,\
                          subject_1,subject_2,teacher_subject,get_train_avg,exp_s,exp_s_2,exp_t_s,Voxel_to_choose,scale_1,scale_2,\
                          vgg_loss,encoder_weights_1,encoder_weights_2,ref,exp_t,exp_ns,exp_ns_2)
    # Transforatmion models
    print("creating maps and transformation models...")
    transf_net_1_to_2,transf_net_2_to_1 = get_transforamtions(encoder_transf_run,train_FMRI_1_s,train_FMRI_2_s,num_n_1,num_n_2,locally_connected,subject_student_1_data,\
                                                               subject_student_2_data,teacher_subject_data,NUM_VOXELS_1,NUM_VOXELS_2,transf_l1_reg,l2_reg_1,l2_reg_2)

    print("creating model...")
    model = encoder_2_subj_NSD(NUM_VOXELS_1, NUM_VOXELS_2, RESOLUTION, encoder_model_1, encoder_model_2,
                            transf_net_1_to_2, transf_net_2_to_1, enc_loss_l2=enc_loss_l2,
                            transf_loss_l2=transf_loss_l2)

    print("compiling model...")
    model.compile(loss={'encoding_1': combined_voxel_loss_fake, 'encoding_2': combined_voxel_loss_fake, \
                        'rec_FMRI_2_from_FMRI_1': combined_voxel_loss_fake,
                        'rec_FMRI_1_from_FMRI_2': combined_voxel_loss_fake, \
                        'rec_FMRI_1_from_enc_2': combined_voxel_loss_fake,
                        'rec_FMRI_2_from_enc_1': combined_voxel_loss_fake, \
                        'rec_enc_1_from_enc_2_ext': combined_voxel_loss_fake,
                        'rec_enc_2_from_enc_1_ext': combined_voxel_loss_fake, \
                        'cycle_from_1': combined_voxel_loss_fake, 'cycle_from_2': combined_voxel_loss_fake,
                        'cycle_from_ext_1': combined_voxel_loss_fake, \
                        'cycle_from_ext_2': combined_voxel_loss_fake}, \
                loss_weights=param_loss_weights, optimizer=Adam(lr=initia_lr, amsgrad=True))

    print("creating callbacks...")
    callback_list = []
    # TensorBoard: nell'originale TensorBoard() scriveva in ./logs, cioe' nel repository in home
    # (quota 50 GB), e con molte esecuzioni la riempiva. Ora la cartella e' TENSORBOARD_DIR
    # (param_paths.py, variabile B2B_TB_DIR), una sottocartella per esecuzione; B2B_TB_DIR=off la disattiva.
    from Utils.params.param_paths import TENSORBOARD_DIR
    if TENSORBOARD_DIR:
        tb_dir = os.path.join(TENSORBOARD_DIR, os.path.basename(transf_weights_1_to_2).replace('.hdf5', ''))
        callback = TensorBoard(log_dir=tb_dir)
        callback.set_model(model)
        callback_list.append(callback)
        print('TensorBoard: ' + tb_dir)
    else:
        print('TensorBoard: disattivato')
    callback_list.append(EpochProgressPrinter())
    if (encoder_transf_run ==0):
        subject_2_cur = teacher_subject
    else:
        subject_2_cur = subject_2
    # Define callbacks for evaluation and lr
    # callback_list.append(corr_metric_callback(train_data=[train_FMRI_1_s, train_FMRI_2_s],
    #                                         test_data=[test_FMRI_1_s, test_FMRI_2_s], tensorboard_cb=callback, \
    #                                         encoder_model=transf_net_1_to_2,
    #                                         name='transformation_s' + str(
    #                                             subject_1) + extra_subj_1 + '_to_s' + \
    #                                             str(subject_2_cur) + extra_subj_2))
    # callback_list.append(corr_metric_callback(train_data=[train_FMRI_2_s, train_FMRI_1_s],
    #                                         test_data=[test_FMRI_2_s, test_FMRI_1_s], tensorboard_cb=callback, \
    #                                         encoder_model=transf_net_2_to_1,
    #                                         name='transformation_s' + str(
    #                                             subject_2_cur) + extra_subj_2 + '_to_s' + \
    #                                             str(subject_1) + extra_subj_1))

    reduce_lr = LearningRateScheduler(step_decay)
    callback_list.append(reduce_lr)
    # Batch generator loaders
    print("creating generators...")
    loader_train = batch_generator_encoder_2_subj_NSD(train_images_1, train_FMRI_1, train_images_2,
                                                    train_FMRI_2,
                                                    train_images_1_s, train_FMRI_1_s, train_images_2_s,
                                                    train_FMRI_2_s,
                                                    batch_paired=batch_size, batch_unpaired=batch_size,
                                                    num_ext_per_class=50,
                                                    ignore_test_fmri_labels=None, max_shift_enc=5)  # ,
    #                                                               ext_imgs=ref != 1)#, non_shared=ref != 1)

    loader_test = batch_generator_encoder_2_subj_NSD(test_images_1, test_FMRI_1, test_images_2, test_FMRI_2,
                                                    test_images_1_s, test_FMRI_1_s, test_images_2_s, test_FMRI_2_s,
                                                    batch_paired=50, batch_unpaired=batch_size,
                                                    num_ext_per_class=50,
                                                    ignore_test_fmri_labels=None, max_shift_enc=0)  # ,#)
    # Train model
    # Passi per epoca (aggiunta nostra, per la diagnostica della Fig. 4). Nell'originale un'epoca e' lunga
    # len(loader_train) = min(coppie "condivise" // batch, non condivisi sogg.2 // batch): con exp_s = 0 le coppie
    # sono al massimo 1000, quindi da 1600 a 6400 non condivisi l'addestramento fa sempre 31 passi per epoca
    # (930 in tutto) e vede solo una parte dei dati. B2B_STEPS_PER_EPOCH (non impostata = originale):
    #   ns  -> max(originale, esempi di training del soggetto 1 // batch): un'epoca = un passaggio sui suoi dati
    #   xK  -> originale moltiplicato per K (es. x4)
    # Il calendario del learning rate (step_decay) resta legato alle epoche, quindi non cambia.
    steps_mode = os.environ.get('B2B_STEPS_PER_EPOCH', '').strip()
    steps_orig = len(loader_train)
    if steps_mode == 'ns':
        steps_per_epoch = max(steps_orig, len(train_FMRI_1) // batch_size)
    elif steps_mode.startswith('x'):
        steps_per_epoch = int(round(steps_orig * float(steps_mode[1:])))
    else:
        steps_per_epoch = steps_orig
    print('passi per epoca: %d (originale %d, B2B_STEPS_PER_EPOCH=%s), epoche %d'
          % (steps_per_epoch, steps_orig, steps_mode or 'non impostata', epochs), flush=True)
    print("fitting...")
    model.fit_generator(loader_train, validation_data=loader_test, epochs=epochs, verbose=0,
                        steps_per_epoch=steps_per_epoch,
                        callbacks=callback_list, workers=1, use_multiprocessing=True)  # epochs
    #save models (spostato prima della valutazione: se la valutazione fallisce, i pesi addestrati non vanno persi)
    print("saving weights...")
    if(encoder_transf_run == 1):
        transf_net_1_to_2.save_weights(transf_weights_1_to_2)
        transf_net_2_to_1.save_weights(transf_weights_2_to_1)
        print('saved: ' + str(transf_weights_1_to_2))
        print('saved: ' + str(transf_weights_2_to_1))
    else:
        encoder_model_1.save_weights(encoder_weights_1)
    print('Correlation Results of the Transforatmion on the Test Set:')
    res = test_model_and_print(transf_net_1_to_2,test_FMRI_1_s,test_FMRI_2_s, bacth_size=16, num_batches=30)

    # Salvataggio dei risultati (aggiunta nostra): se B2B_RESULTS_DIR e' impostata, scrive un CSV di una
    # riga per esecuzione. La metrica del paper e' quella della direzione 1->2 (fMRI reale del soggetto 1
    # trasformata vs fMRI reale del soggetto 2 sulle immagini condivise di test), come sopra. Si salva anche
    # la direzione inversa 2->1 (colonne rev_*), addestrata nella stessa esecuzione: informazione in piu',
    # non usata per riprodurre la figura.
    results_dir = os.environ.get('B2B_RESULTS_DIR', '').strip()
    if results_dir and encoder_transf_run == 1:
        import csv
        from Utils.seeds import get_seed
        from Utils.dataset_ids import laion_split_used
        print('Direzione inversa (2->1), solo per i CSV:')
        res_rev = test_model_and_print(transf_net_2_to_1, test_FMRI_2_s, test_FMRI_1_s, bacth_size=16, num_batches=30)
        os.makedirs(results_dir, exist_ok=True)
        row = {'s1': subject_1, 's1_data': subject_student_1_data, 's2': subject_2, 's2_data': subject_student_2_data,
               'teacher': 0 if ref == 1 else teacher_subject,
               'teacher_data': -1 if ref == 1 else teacher_subject_data,
               'ref': ref, 'exp_s': exp_s, 'exp_ns': exp_ns, 'exp_s_2': exp_s_2, 'exp_ns_2': exp_ns_2,
               'laion_split': laion_split_used(subject_student_1_data, subject_student_2_data, teacher_subject_data),
               'n_train_1': len(train_FMRI_1), 'n_train_2': len(train_FMRI_2),
               'n_pairs_1': len(train_FMRI_1_s), 'n_pairs_2': len(train_FMRI_2_s),
               'steps_per_epoch': steps_per_epoch, 'epochs': epochs,
               'run_tag': run_tag, 'seed': get_seed(),
               'slurm_job': os.environ.get('SLURM_JOB_ID', ''),
               'time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
               'weights': transf_weights_1_to_2}
        row.update(res)
        row.update({'rev_' + k: v for k, v in res_rev.items() if k not in ('n_voxels', 'n_test')})
        row['rev_n_voxels'] = res_rev['n_voxels']
        out = os.path.join(results_dir, os.path.basename(transf_weights_1_to_2).replace('.hdf5', '.csv'))
        with open(out, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            w.writeheader()
            w.writerow(row)
        print('risultati salvati in: ' + out)


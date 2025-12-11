import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import pickle
import os
from natsort import natsorted

verbose = False

# INPUT DATA
path = r'/home/adam/mnt/SKINFAXE/clinical_platelets_2023/_clinical_tub+vwf/_borderline/'
# path = filedialog.askdirectory()

# OUTPUT DATA
save_path = r'/home/adam/PycharmProjects/SSIM_ML/data/'

dirlist = natsorted([f for f in os.listdir(path) if 'msr' not in f and 'Thumbs.db' not in f])

# LOAD SAVED MODEL
TF_MODEL_FILE_PATH = 'model_tub.tflite'
class_names = ['central', 'homogenous', 'ring']

interpreter = tf.lite.Interpreter(model_path=TF_MODEL_FILE_PATH)
interpreter.allocate_tensors()
sig_list = interpreter.get_signature_list()
print(sig_list['serving_default'])

classify_lite = interpreter.get_signature_runner('serving_default')

for d in dirlist[:]:

    src = path + d + '/'

    sample_set = d.split('_')[1] + '_' + d.split('_')[2]

    filelist = natsorted([f for f in os.listdir(src) if '.npy' in f and 'STED_' in f and 'Ch2' in f])

    try:
        with open(save_path + sample_set + '.pkl', mode='rb') as infile:
            plt_dict = pickle.load(infile)
    except FileNotFoundError:
        plt_dict = {'fname': [], 'class': [], 'confidence': []}

    # # TESTING
    # test_path = r'\\SKINFAXE\biomolphysics\Data\#Platelet_cytoskeleton_clinical\clinical_platelets_2023\_clinical_tub\20240214_baseline_tub\6_STED_KOD513_-(C1)_Tub(C2)_BR1_TR1_Ch2.npy'
    # img_array = np.load(test_path)
    # img_array = (img_array / np.max(img_array)) * 255
    # img_array = np.expand_dims(img_array, 2)
    # img_array = img_array.astype(np.float32)
    # img_batch = tf.expand_dims(img_array, 0) # Create a batch
    #
    # test_path = r'\\SKINFAXE\biomolphysics\Data\#Platelet_cytoskeleton_clinical\clinical_platelets_2023\_clinical_tub\20240214_baseline_tub\6_STED_KOD513_-(C1)_Tub(C2)_BR1_TR1_Ch2.tif'
    # img = tf.keras.utils.load_img(
    #     test_path, color_mode='grayscale', target_size=(300, 300)
    # )
    # img_array2 = tf.keras.utils.img_to_array(img)
    # img_batch2 = tf.expand_dims(img_array2, 0) # Create a batch
    #
    # predictions_lite = classify_lite(keras_tensor=img_batch)['output_0']
    # predictions_lite2 = classify_lite(keras_tensor=img_batch2)['output_0']
    # score_lite = tf.nn.softmax(predictions_lite)
    # score_lite2 = tf.nn.softmax(predictions_lite2)
    # plt.figure(figsize=(16, 6))
    # plt.suptitle('Testing')
    # plt.subplot(1, 2, 1)
    # plt.imshow(img_array, cmap='plasma')
    # plt.title('This image belongs to {} with a {:.2f} percent confidence. (npy)'
    #           .format(class_names[np.argmax(score_lite)], 100 * np.max(score_lite)))
    # plt.axis("off")
    # plt.subplot(1, 2, 2)
    # plt.imshow(img_array2, cmap='plasma')
    # plt.title('This image belongs to {} with a {:.2f} percent confidence. (tif)'
    #           .format(class_names[np.argmax(score_lite2)], 100 * np.max(score_lite2)))
    # plt.axis("off")
    # plt.show()

    # CLASSIFICATION
    for f in filelist:
        print(f)
        img_array = np.load(src + f)
        # img_array = np.pad(img_array, ((0,31),(0,31)), mode='constant', constant_values=0)
        img_array = (img_array / np.max(img_array)) * 255
        img_array = np.expand_dims(img_array, 2)
        img_array = img_array.astype(np.float32)
        img_batch = np.expand_dims(img_array, 0) # Create a batch

        # img = tf.keras.utils.load_img(
        #     path + f, color_mode='grayscale', target_size=(300, 300)
        # )
        # img_array = tf.keras.utils.img_to_array(img)
        # img_batch = tf.expand_dims(img_array, 0)  # Create a batch

        predictions_lite = classify_lite(keras_tensor=img_batch)['output_0']
        score_lite = tf.nn.softmax(predictions_lite)

        plt_dict['fname'].append(f)
        plt_dict['class'].append(class_names[np.argmax(score_lite)])
        plt_dict['confidence'].append(np.max(score_lite))

        if verbose:
            plt.figure(figsize=(10, 6))
            plt.imshow(img_array, cmap='hot')
            plt.title('This image most likely belongs to {} with a {:.2f} percent confidence.'
                      .format(class_names[np.argmax(score_lite)], 100 * np.max(score_lite)))
            plt.suptitle(f)
            plt.axis("off")
            plt.show()

    # SAVE RESULTS
    name = save_path + sample_set + '.pkl'
    with open(name, 'wb') as f:
        pickle.dump(plt_dict, f)
import numpy as np
import matplotlib.pyplot as plt

from scipy.ndimage import gaussian_filter
from sim_def import AddNoise
from sim_def import Stretch
from sim_def import DelPart
from PIL import Image as im
from alive_progress import alive_bar

iteration = 1001
verbose = False
image_size = 300

with alive_bar(iteration-1, force_tty=True) as bar:
    for i in range(1, iteration):
        save_path = r'e:\_ML\tub\v2\sim_images_ring_intact/'

        img = np.zeros([image_size,image_size])

        ring_pos = np.array([image_size / 2, image_size / 2])

        a, b = ring_pos[0], ring_pos[1]
        r = np.random.randint(40, 100) #Radius of platelet
        EPSILON = 15 #Ring thickness
        rng_switch_central = np.random.randint(1, 3) #Central brightness switch (if "1", high)
        rng_switch_outer = np.random.randint(1, 8)  # Perimeter brightness switch (if "1", high)
        for y in range(image_size):
            for x in range(image_size):
                # segmenting the circle to 3 areas (perimeter, ring, central)
                if abs((x - a) ** 2 + (y - b) ** 2) < r ** 2.1:
                    if rng_switch_central == 1 and rng_switch_outer == 1:
                        img[y][x] = np.random.randint(1, 100) #Perimeter brightness
                if abs((x - a) ** 2 + (y - b) ** 2 - r ** 2) < EPSILON ** 2:
                    img[y][x] = np.random.randint(100, 600) #Ring intensity
                if abs((x - a) ** 2 + (y - b) ** 2) < r ** 2:
                    if rng_switch_central == 1:
                        img[y][x] = np.random.randint(1, 100) #Central brightness, high
                    else:
                        img[y][x] = np.random.randint(1, 10) #Central brightness, low

        img_stretch = Stretch(img, r) #Platelet distortion

        # img_delpart = DelPart(img_stretch, r) #Removing part of platelet
        #
        # imgblr = gaussian_filter(img_delpart, sigma=3) #Gauissian blur
        imgblr = gaussian_filter(img_stretch, sigma=3) #Gauissian blur

        imgnse = AddNoise(imgblr) #Add noise

        imgnse[imgnse > 255] = 255
        imgnse8bit = imgnse.astype(np.uint8)

        if verbose:
            fig,ax=plt.subplots(1, 6, figsize=(12,5))
            ax[0].imshow(img,cmap='hot')
            ax[1].imshow(img_stretch, cmap='hot')
            ax[2].imshow(img_delpart, cmap='hot')
            ax[3].imshow(imgblr,cmap='hot')
            ax[4].imshow(imgnse, cmap='hot')
            ax[5].imshow(imgnse8bit, cmap='hot')
            plt.show()

        data = im.fromarray(imgnse8bit)
        data.save(save_path + 'training_image_full_ring_' + str(i) + '.png')

        bar()
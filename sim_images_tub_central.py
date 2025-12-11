import numpy as np
import matplotlib.pyplot as plt

from scipy.ndimage import gaussian_filter
from sim_def import AddNoise
from sim_def import Stretch
from sim_def import DelPart
from sim_def import CreatePos
from PIL import Image as im
from alive_progress import alive_bar

iteration = 1001
verbose = False

image_size = 300

with alive_bar(iteration-1, force_tty=True) as bar:
    for i in range(1, iteration):
        save_path = r'e:\_ML\tub\sim_images_central/'

        img = np.zeros([image_size,image_size])

        ring_pos = np.array([image_size / 2, image_size / 2])

        a, b = ring_pos[0], ring_pos[1]
        r = np.random.randint(40, 100)
        for y in range(image_size):
            for x in range(image_size):
                if abs((x - a) ** 2 + (y - b) ** 2) < r ** 2:
                    img[y][x] = np.random.randint(0, 50)

        no_stimuli = np.random.randint(2, 6)
        random_rings = np.array(CreatePos(r/3, image_size, 10, no_stimuli))
        random_rings += image_size / 2
        random_rings = random_rings.astype('int16')
        for j in random_rings:
            a, b = j[0], j[1]
            r2 = r / 6
            for y in range(image_size):
                for x in range(image_size):
                    # see if we're close to (x-a)**2 + (y-b)**2 == r**2
                    if abs((x - a) ** 2 + (y - b) ** 2) < r2 ** 2:
                        img[y][x] = np.random.randint(75, 150)

        img_stretch = img
        for j in range(3):
            img_stretch = Stretch(img_stretch, r)

        img_delpart = DelPart(img_stretch, r)

        imgblr = gaussian_filter(img_delpart, sigma=3)

        imgnse = AddNoise(imgblr)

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
        data.save(save_path + 'training_image_central_' + str(i) + '.png')

        bar()
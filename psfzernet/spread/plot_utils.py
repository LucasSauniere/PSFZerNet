import numpy as np ; from matplotlib import pyplot as plt

def plot_images(images, num_images=6):    
    fig, axes = plt.subplots(1, num_images,figsize=(20, 3),facecolor='None')
    for i, ax in enumerate(axes.flat):
        ims = ax.imshow(images[i, :, :, :], 
                # interpolation='spline16',
                cmap='jet'
                )
        # cb = plt.colorbar(ims, ax=ax, fraction=0.046, pad=0.04)
        # ax.set_xlabel(xlabel)
        ax.set_xticks([])
        ax.set_yticks([])
    plt.show()


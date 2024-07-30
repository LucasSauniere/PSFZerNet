import torch
from torchvision.utils import make_grid
from torchvision.transforms import ToPILImage

import IPython
from matplotlib import pyplot as plt

def normalize_im(images):
    shape = images.shape
    images = images.view(shape[0], -1)
    images -= images.min(1, keepdim=True)[0]
    images /= images.max(1, keepdim=True)[0]
    return images.view(shape)

def show_images(batches, titles=None):
    # Ensure batches is a list
    if not isinstance(batches, list):
        batches = [batches]

    num_batches = len(batches)
    fig, axs = plt.subplots(1, num_batches, figsize=(num_batches * 8, 8))

    if titles is None:
        titles = [""] * num_batches

    for i, batch in enumerate(batches):
        # Move the tensor to CPU and convert to NumPy array before plotting
        batch = batch.cpu()
        im = torch.permute(make_grid(normalize_im(batch)), (1, 2, 0))

        if num_batches == 1:
            axs.imshow(im)
            axs.set_title(titles[i])
            axs.axis('off')
        else:
            axs[i].imshow(im)
            axs[i].set_title(titles[i])
            axs[i].axis('off')

    plt.show()
    # return [torch.permute(make_grid(normalize_im(batch.cpu())), (1, 2, 0)) for batch in batches]


def display_schedules(schedules, titles=None):
    """
    Takes as input a list of schedules, and plots them.
    """
    if not isinstance(schedules, list):
        schedules = [schedules]

    num_schedules = len(schedules)
    fig = plt.figure(figsize=(10, 3))
    ax = fig.add_subplot(111)

    if titles is None:
        titles = [""] * num_schedules

    for i, schedule in enumerate(schedules):
        size_schedule = len(schedule['sqrt_alphas_cumprod'])
        ax.plot(range(size_schedule), schedule['sqrt_alphas_cumprod'], color='C'+str(i+1), label=titles[i])

    ax.set_xlabel("Step") ; ax.set_ylabel("alpha_bar") ; ax.set_title("Linear and Cosine schedules")
    plt.legend() ; plt.show()

def make_gif(frame_list):
    to_pil = ToPILImage()
    frames = [to_pil(make_grid(normalize_im(tens_im))) for tens_im in frame_list]
    frame_one = frames[0]
    frame_one.save("sampling_psf_2.gif.png", format="GIF", append_images=frames[::5], save_all=True, duration=10, loop=0)
    
    return IPython.display.Image(filename="./sampling_psf_2.gif.png")


def plot_learning_rate(history, logscale=True, savename=None):
    # from matplotlib import cm
    from matplotlib import colormaps
    fig, ax1 = plt.subplots(figsize=(10, 5))
    if logscale:
        ax1.set_yscale('log')
    ax1.set_ylim(1e-4, 1e-0) # For Loss
    ax2 = ax1.twinx()
    ax2.set_ylim(-100,40) # For PSNR

    # colors = cm.get_cmap('jet_r', 12)
    colors = colormaps['jet_r']
    # display(colors)

    ax1.plot(history['train_loss'], color=colors(0.2), label='Train Loss')
    ax1.plot(history['val_loss'], color= colors(0.3), label='Validation Loss', linestyle='--')

    try : 
        ax2.plot(history['train_psnr'], color=colors(0.8), label='Train PSNR')
    except : 
        pass
    ax2.plot(history['val_psnr'], color=colors(0.7), label='Validation PSNR', linestyle='--')

    ax1.set_xlabel('Epoch index')
    ax1.set_ylabel('Loss', color=colors(0.2))
    ax2.set_ylabel('PSNR', color=colors(0.8))

    ax1.tick_params(axis='y', colors=colors(0.2))
    ax2.tick_params(axis='y', colors=colors(0.8))

    fig.legend(loc='right', bbox_to_anchor=(1, 0.5), bbox_transform=ax1.transAxes)

    plt.title('Loss and PSNR along epochs')
    if savename:
        plt.savefig(savename + '.png', dpi=300)
    plt.show()

import numpy as np 

import os

import h5py

from sklearn.model_selection import train_test_split

global_path = "/datadec/cppm/sauniere/PSFCraft"

get_path_data = lambda optics_name : os.path.join(global_path,optics_name,'Datasets')
get_path_model = lambda optics_name : os.path.join(global_path,optics_name,'Models')

def list_datasets(optics_name):
    """
    Returns the list of datasets available for the given optics.
    """
    path = get_path_data(optics_name)
    return os.listdir(path)


############################### DICTIONNARIES ###############################

# Optical aberrations names given following the Noll indexation
Optical_aberration_names = [ name.title() for name in [
    'piston', 'tip', 'tilt', 'defocus', 'oblique astigmatism', 'vertical astigmatism', 'vertical coma', 'horizontal coma',
    'vertical trefoil', 'oblique trefoil', 'primary spherical', 'vertical secondary astigmatism',
    'oblique secondary astigmatism', 'vertical quadrafoil', 'oblique quadrafoil', 'horizontal secondary coma',
    'vertical secondary coma', 'horizontal secondary trefoil', 'vertical secondary trefoil', 'secondary spherical',
    'oblique tertiary astigmatism', 'vertical tertiary astigmatism', 'oblique secondary quadrafoil',
    'vertical secondary quadrafoil', 'vertical tertiary coma', 'horizontal tertiary coma', 'vertical tertiary trefoil',
    'horizontal tertiary trefoil', 'tertiary spherical', 'vertical quaternary astigmatism', 'oblique quaternary astigmatism',
    'horizontal quaternary coma', 'vertical quaternary coma', 'horizontal quaternary trefoil', 'vertical quaternary trefoil',
    'quaternary spherical'
]]
Aberrations_abbreviations = [('Vertical','V.'),('Horizontal','H.'),('Oblique','Ob.'),
                         ('Primary','1st'),('Secondary','2nd'),('Tertiary','3rd'),('Quaternary','4th'),
                         ('Astigmatism','Astig.'),('Coma','Coma'),
                         ('Trefoil','Trefoil'),('Spherical','Sph.'),('Quadrafoil','Quadrafoil')]

Optical_aberration_names_short = Optical_aberration_names
for old,new in Aberrations_abbreviations:
    Optical_aberration_names_short = [abb.replace(old,new) for abb in Optical_aberration_names_short]

Symmetrical_orders_indexes = [4, 5, 6, 11, 12, 13, 14, 15, 22, 23, 24, 25, 26, 27, 28, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, \
                        80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120]
Symmetrical_orders_indexes = [i-1 for i in Symmetrical_orders_indexes] 

############################### MAIN HANDLERS ###############################

def arrs_add_noise(arrays,SNR):
    """
    Adds random noise to each image resulting in a required SNR.
    """
    noisy_arrays = np.zeros(arrays.shape)
    for i in range(arrays.shape[0]):
        noisy_arrays[i] = add_noise(arrays[i],SNR)
    return(noisy_arrays)

def add_noise(img,SNR):
    # Calculate the signal power
    signal_power = np.sqrt(np.sum(img**2))
    # Calculate the noise power
    noise_power = signal_power/SNR
    # Generate Gaussian noise
    noise = np.random.normal(
        scale=noise_power, size=img.shape)
    # Add the noise to the image
    noisy_img = img + noise

    return(noisy_img)


class PSF_Reader: 
    """
    This class is used to read the PSFs from a file.
    """

    def __init__(self, filename_psfs):
        self.filename_psfs = filename_psfs
        optics_name = filename_psfs.split("_")[0]
        self.filepath = os.path.join(get_path_data(optics_name),filename_psfs)
        if not os.path.exists(self.filepath):
            raise FileNotFoundError(f"File not found: {self.filepath}")
        self.file = h5py.File(self.filepath, 'r')

        self.size_psf = self.file['METADATA']['size_psf'][()]
        self.N_orders = self.file['METADATA']['n_orders'][()]
        self.N_psfs = self.file['METADATA']['n_psfs'][()]
        self.min_J = 1
        self.max_J = self.file['METADATA']['max_J'][()]
        self.wfe_budget = self.file['METADATA']['wfe_budget'][()]
        self.chromatism = self.file['METADATA']['chromatism'][()]

        if self.chromatism == 'poly':
            self.sampling_wl = self.file['METADATA']['sampling_wl'][()]
            self.spectral_types = self.file['METADATA']['spectral_types'][()]
        else:
            self.source = self.file['METADATA']['wavelength'][()]

        self.all_psfs = self.file['DATA']['all_psfs'][()]
        self.all_oversamp_psfs = self.file['DATA']['all_psfs_oversamp'][()]
        self.all_weights = self.file['DATA']['all_weights'][()]

        self.psf_wo_aberration = self.file['METADATA']['PSF_wo_aberration'][()]


    def normalization(self,X,X_noisy,Y,Y_abs,norm_psf='min_max',norm_weights='max'):
        '''
        Normalize the data with different methods and returns normalized_psfs,normalized_weights.
        By default it is min-max normalization for psfs and max for weights.
        type = 'none', 'max' , 'min_max' , 'mean' , 'z_score' 
            - None: This method does not normalize the data.
            - Max normalization: This method scales the data so that it has a maximum of one.
            - Min-Max normalization: This method scales the data so that it falls within a range of [0,1].
            - Mean normalization: This method scales the data so that it has a mean of zero.
            - Z-Score normalization: This method scales the data so that it has a mean of zero and a standard deviation of one.
        '''
        self.norm_psf = norm_psf ; self.norm_weights = norm_weights
        output = []
        for count,type,data in zip(range(4),[norm_psf,norm_psf,norm_weights,norm_weights],[X,X_noisy,Y,Y_abs]):
            normalized_data = np.zeros(data.shape)
            if type == 'none':
                normalized_data = data
            elif type == 'max':
                normalized_data = data/data.max() if count == 0 else data*1e9/max(self.wfe_budget)
            elif type == 'min_max':
                normalized_data = (data - data.min()) / (data.max() - data.min())
            elif type == 'mean':
                normalized_data = data - data.mean()
            elif type == 'z_score':
                normalized_data = (data - data.mean()) / data.std()
            output.append(normalized_data)
        # self.modif_psfs, self.modif_weights = output
        return(output)
    
    def preprocess(self,noise=None):
        '''
        Preprocess the data by resizing the images and normalizing them.
        noise : int, SNR value for the noisy data
        '''
        print("Beginning preprocessing...")
        psfs,weights = self.all_psfs, self.all_weights[:,1:] # We remove the first column which is the piston

        self.X = psfs ; self.Y = weights
        if noise!=None:
            self.X_noisy = self.noisy_data(SNR=noise)
        else : 
            self.X_noisy = np.zeros(self.X.shape)

        # Avoid symmetries issues with weights 
        sym_orders = [4, 5, 6, 11, 12, 13, 14, 15, 22, 23, 24, 25, 26, 27, 28, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, \
                        80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 107, 108, 109, 110, 1101, 112, 113, 114, 115, 116, 117, 118, 119, 120]
        # Given in Noll index, the defocus is the first symmetric order at 3 (in Python its index is 2), then :
        sym_orders = [i-self.min_J for i in sym_orders] 
        def sym_to_abs(weights,minJ=1):
            weights_abs = np.copy(weights)
            for i in range(weights.shape[0]):
                for j in range(weights.shape[1]):  
                    if j+minJ in sym_orders : 
                        weights_abs[i,j] = np.abs(weights[i,j])
            return weights_abs

        self.Y_abs = sym_to_abs(self.Y)

        # Normalization of the PSFs
        self.X_N, self.X_noisy_N, self.Y_N, self.Y_abs_N = self.normalization(self.X,self.X_noisy,self.Y,self.Y_abs,norm_psf='min_max',norm_weights='max')
        self.N_orders = self.Y.shape[1]

        print('Preprocessing done !')

        return self.X_N, self.X_noisy_N, self.Y_N, self.Y_abs_N

        # return x_train, y_train, x_test, y_test 

    def noisy_data(self,SNR = 5):
        X_noisy = arrs_add_noise(self.X,SNR)
        return X_noisy
    
    def get_psf(self, index):
        """
        Returns the PSF at the given index.
        """
        return self.all_psfs[index]

    def get_weight(self, index):
        """
        Returns the weight at the given index.
        """
        return self.all_weights[index]
    

# def split_data(*arrays, train_ratio=0.7, test_ratio=0.2, validation_ratio=0.1,random_state=1):
#     from sklearn.model_selection import train_test_split
#     if round(sum([train_ratio, test_ratio, validation_ratio]),9) != 1.0:
#         raise ValueError("The ratios must sum up to 1.")

#     splitted_arrays = train_test_split(*arrays, test_size=1 - train_ratio,random_state=random_state)
#     train , test = splitted_arrays[::2], splitted_arrays[1::2]
#     if validation_ratio != 0:
#         splitted_arrays = train_test_split(*train, test_size=test_ratio/(test_ratio + validation_ratio),random_state=random_state)
#         validation , train = splitted_arrays[::2], splitted_arrays[1::2]
#         return train, test, validation
#     else:
#         return train, test
    
def split_data(X,Y,train_ratio=0.7, test_ratio=0.2, validation_ratio=0.1,random_state=1):
    x_train, x_test, y_train, y_test = train_test_split(X, Y, test_size=1 - train_ratio,random_state=random_state)
    x_val, x_test, y_val, y_test = train_test_split(x_test, y_test, test_size=test_ratio/(test_ratio + validation_ratio),random_state=random_state)
    return x_train, x_test, x_val, y_train, y_test, y_val
    


from matplotlib import pyplot as plt
def imshow_comparison(X,*kwargs,titles=[],n=6,random=False):
    '''
    Allows to compare the PSFs, for example the original PSFs, the noisy PSFs and the denoised PSFs
    titles : list of str is the list of titles for each dataset
    n : int is the number of PSFs to compare per dataset
    '''
    list_kwargs = [X] + [e for e in kwargs]
    if len(titles)!=len(list_kwargs):
        raise ValueError('The number of titles must be equal to the number of datasets')
    n_rows , n_cols = 1+len(kwargs) , n
    fig,axes = plt.subplots(n_rows,n_cols,figsize=(18,2*(1+len(kwargs))))
    # n_rows , n_cols = ( 1, axes.shape[1]) if len(kwargs) == 0 else (axes.shape[1] , axes.shape[0])
    
    for col in range(n_cols):
        for row in range(n_rows):
            try : 
                ax = axes[row,col]
            except :
                ax = axes[col]
            np.random.seed(0)
            list_indexes = [np.random.randint(0,X.shape[0]-1) for i in range(n)]
            im = ax.imshow(list_kwargs[row][list_indexes[col]] if random else list_kwargs[row][col],cmap = 'jet')
            ax.set_ylabel(titles[row] if col==0 else '')
            plt.colorbar(im,ax=ax,fraction=0.046, pad=0.04
                         )
            # ax.set_title(f'PSF {list_indexes[col]}' if random else f'PSF {col}')
    plt.suptitle('Image samples from dataset(s)')
    plt.show()

def example_predictions(x_test,y_test,predictions_test,budget_wfe,savename=None):
    '''
    Plot the predictions of the model on the test set
    '''
    N_orders = y_test.shape[1]
    budget_wfe_m = budget_wfe*1e-9
    max_budget = np.max(budget_wfe_m)
    fig, axes = plt.subplots(2, 6, figsize=(20, 6))
    for row in range(axes.shape[0]):
        for col in range(axes.shape[1]):
            i = row*axes.shape[1] + col
            ax = axes[row,col]
            if row%2 == 0:
                ax.imshow(x_test[col], cmap='jet')
                ax.set(xticks=[], yticks=[])
                # ax.set_title('PSF n°{}'.format(i+1))
                # ax.set_xlabel(str([sci_not(num) for num in list(weights[i])]))
                # ax.set_ylabel('PSF')
            else:
                ax.plot(range(N_orders),y_test[col],label='True',color='g')
                ax.plot(range(N_orders),predictions_test[col],label='Predicted',color='b')
                ax.set_ylim(-1.1,1.1)
                ax.fill_between(range(N_orders),-budget_wfe_m[1:]/max_budget,budget_wfe_m[1:]/max_budget,alpha=0.2,color="red")
                if N_orders<40:
                    ax.set_xticks(range(N_orders),Optical_aberration_names_short[1:N_orders+1],rotation=60)
                    ax.tick_params(axis='both', which='major', labelsize=6)
                ax.set_ylabel('WFE (nm)' if col==0 else '')
                ax.legend(loc='upper right')

                # Adding vertical dotted lines to mark symmetrical orders 
                major_ticks = np.arange(0, N_orders, 1)
                # minor_ticks = np.arange(0, N_orders, 1)

                ax.set_xticks(major_ticks)
                # ax.set_xticks(minor_ticks, minor=True)
                ax.grid(True)
                a = ax.get_xgridlines()
                for i in range(len(a)):
                    if i+1 in Symmetrical_orders_indexes:
                        a[i].set_color('red')
                        a[i].set_linewidth(2)
                        a[i].set_linestyle('--')
    # plt.tight_layout()
    plt.suptitle('Estimated Zernike Polynomials coefficients for random PSFs in the dataset')
    plt.savefig(savename+'.png',dpi=300) if savename!= None else None
    plt.show()
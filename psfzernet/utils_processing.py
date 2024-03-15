
import numpy as np 

import os

import h5py

from sklearn.model_selection import train_test_split

# Environment variable pointing where the datasets and models are stored.
global_path = "/datadec/cppm/sauniere/PSFCraft"

get_path_data = lambda optics_name,optics_version : os.path.join(global_path,optics_name,optics_version)
get_path_model = lambda optics_name,optics_version : os.path.join(global_path,optics_name,optics_version)
def list_datasets(optics_name='', optics_version='', psf_size='', num_psfs='', N_orders='', chromatism=''):
    """
    List all the datasets that match the given parameters. If no parameters are given, all datasets are listed.
    """
    def get_matches(file):
        """
        Returns True if the given file matches the given parameters.
        """
        params = [optics_name, optics_version, psf_size, num_psfs, N_orders, chromatism]
        empty_params = [True if param == '' else False for param in params] ; matches = [] ; prefixes = ['', '_v', '_N', '_P', '_J', '_Ch']
        if all(empty_params):
            return True  # No filters applied, so all files match
        else:
            for prefix, param, empty_param in zip(prefixes, params, empty_params):
                if empty_param:
                    matches.append(True)
                else:
                    matches.append(prefix + param in file)
        return all(matches)  # Return True if all filters match

    filenames = []
    for _, _, files in os.walk(global_path):
        for file in files:
            if get_matches(file):
                filenames.append(file)
    if filenames == []:
        print('No files found with the given parameters')
    else:
        return filenames

def list_all_models(optics_name):
    path = get_path_model(optics_name)
    return os.listdir(path)

def list_models(dataset_name):
    """
    Returns the list of models available for the given optics.
    """
    optics_name = dataset_name.split("_")[0]
    path = get_path_model(optics_name)
    return [filename for filename in os.listdir(path) if dataset_name in filename]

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

def sym_to_abs(weights,minJ=1):
    """
    
    """
    weights_abs = np.copy(weights)
    for i in range(weights.shape[0]):
        for j in range(weights.shape[1]):  
            if j+minJ in Symmetrical_orders_indexes : 
                weights_abs[i,j] = np.abs(weights[i,j])
    return weights_abs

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
        subversion = 'N' in filename_psfs.split("_")[3]
        optics_version = filename_psfs.split("_")[1]+'_'+filename_psfs.split("_")[2] if subversion else filename_psfs.split("_")[1]
        self.filepath = os.path.join(get_path_data(optics_name,optics_version),filename_psfs)
        if not os.path.exists(self.filepath):
            raise FileNotFoundError(f"File not found: {self.filepath}")
        
        file = h5py.File(self.filepath, 'r')

        self.size_psf = file['METADATA']['size_psf'][()]
        self.min_J = 1
        self.N_orders = file['METADATA']['n_orders'][()] - self.min_J
        self.N_psfs = file['METADATA']['n_psfs'][()]
        self.max_J = file['METADATA']['max_J'][()]
        self.wfe_budget = file['METADATA']['wfe_budget'][()]
        self.chromatism = file['METADATA']['chromatism'][()]

        if self.chromatism == 'poly':
            self.sampling_wl = file['METADATA']['sampling_wl'][()]
            # self.spectral_types = file['METADATA']['spectral_types'][()]
        else:
            self.source = file['METADATA']['wavelength'][()]

        # Too much memory taken when saving it in the object
        # self.all_psfs = file['DATA']['all_psfs'][()]
        # self.all_oversamp_psfs = file['DATA']['all_psfs_oversamp'][()]
        # self.all_weights = file['DATA']['all_weights'][()]

        self.psf_wo_aberration = file['METADATA']['PSF_wo_aberration'][()]

        if file.__bool__():
            file.close()

    def get_psfs_weights(self,oversampled=False):
        print('Retrieving the psfs and weights.')
        file = h5py.File(self.filepath, 'r')
        if oversampled : 
            psfs,weights = file['DATA']['all_psfs_oversamp'][()],file['DATA']['all_weights'][()]
        else : 
            psfs,weights = file['DATA']['all_psfs'][()],file['DATA']['all_weights'][()]

        if file.__bool__():
            file.close()
        return psfs,weights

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
    
    def preprocess(self,oversampled=False,noise=None):
        '''
        Preprocess the data by resizing the images and normalizing them.
        noise : int, SNR value for the noisy data
        '''
        print("Beginning preprocessing...")
        psfs,weights = self.get_psfs_weights(oversampled=oversampled)
        psfs,weights = psfs,weights[:,1:] # We remove the first column which is the piston
        # psfs,weights = self.all_psfs, self.all_weights[:,1:] # We remove the first column which is the piston

        # self.X = psfs ; self.Y = weights
        if noise!=None:
            psfs_noisy = self.noisy_data(psfs,SNR=noise)
        else : 
            psfs_noisy = np.zeros(psfs.shape)

        # Operation to make all ambiguous coefficients absolute.
        weights_abs = sym_to_abs(weights)

        # Normalization of the PSFs
        X_N, X_noisy_N, Y_N, Y_abs_N = self.normalization(psfs,psfs_noisy,weights,weights_abs,norm_psf='min_max',norm_weights='max')
        # self.N_orders = Y_N.shape[1]

        print('Preprocessing done !')

        return X_N, X_noisy_N, Y_N, Y_abs_N

        # return x_train, y_train, x_test, y_test 

    def noisy_data(self,X,SNR = 5):
        X_noisy = arrs_add_noise(X,SNR)
        return X_noisy
    
    def list_trained_models(self):
        return list_models(dataset_name=self.filename_psfs)
    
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

# class PSFZerNet:
#     """
#     prefix is optional and add something to the beginning of the saved model name.
#     """
#     def __init__(self,reader,model,prefix=""):
#         try : 
#             self.model_name = model.name
#         except:
#             print('Name not found from built-in model.')
#             self.model_name = input("Enter model name : ")
#         print('Model name : ',self.model_name)
#         self.model = model     

#         self.filename_psfs = filename_psfs
#         optics_name = filename_psfs.split("_")[0]
#         subdirectory = get_path_model(optics_name)
#         print('Subdirectory : ',subdirectory)
#         full_name_save_model = self.model_name+'_'+prefix+'_'+self.filename_psfs.replace('.hdf5','')+'.h5'
#         full_name_save_model = full_name_save_model.replace('__','_')
#         print(full_name_save_model)
#         path_save_model = os.path.join(subdirectory,full_name_save_model)

#         self.subdir , self.name_save_model,self.full_name_save_model,self.path_save_model  = subdirectory,self.filename_psfs.replace('hdf5',''),full_name_save_model,path_save_model

#     def save_trained_model(self):
#         if self.full_name_save_model in os.listdir(self.subdir):
#             print("BDD already exists.")
#             remove = input("Replace trained model ? (y/n)")
#             if remove == "y":
#                 os.remove(self.path_save_model)
#                 print("Existing trained model removed") 
#                 trained_model = self.model.save(self.path_save_model)
#                 print('New trained model successfully saved.') 
#             else:
#                 print("Existing trained model not removed.")
#         else:
#             trained_model = self.model.save(self.path_save_model)
#             print('Trained model successfully saved.') 

#     def load_trained_model(self):
#         if self.full_name_save_model in os.listdir(self.subdir):
#             from tensorflow import keras
#             trained_model = keras.models.load_model(self.path_save_model)
#             print('Trained model successfully loaded.')
#             return(trained_model)
#         else : 
#             print(f"No existing Trained model with name : {self.model_name+'_'+self.name_save_model+'.h5'} found.")
#             return(None)
    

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
    
# def split_data(X,Y,train_ratio=0.7, test_ratio=0.2, validation_ratio=0.1,random_state=1):
#     x_train, x_test, y_train, y_test = train_test_split(X, Y, test_size=1 - train_ratio,random_state=random_state)
#     x_val, x_test, y_val, y_test = train_test_split(x_test, y_test, test_size=test_ratio/(test_ratio + validation_ratio),random_state=random_state)
#     return x_train, x_test, x_val, y_train, y_test, y_val

# def split_data(*arrays,train_ratio=0.7, test_ratio=0.2, validation_ratio=0.1,random_state=1):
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
    

def train_test_validation_split(*arrays, train_ratio=0.7, test_ratio=0.2, validation_ratio=0.1, random_state=None):
    """
    Split input arrays into train, test, and validation sets.

    Args:
    - *arrays: Variable length list of arrays to split.
    - train_ratio (float): Ratio of the dataset to include in the train split (default: 0.7).
    - test_ratio (float): Ratio of the dataset to include in the test split (default: 0.2).
    - validation_ratio (float): Ratio of the dataset to include in the validation split (default: 0.1).
    - random_state (int or RandomState instance): Controls the random seed for reproducibility (default: None).

    Returns:
    - train_datasets, test_datasets, validation_datasets: Tuples containing the split datasets for each input array.
    """
    # Ensure ratios sum up to 1
    if round(sum([train_ratio, test_ratio, validation_ratio]), 9) != 1.0:
        raise ValueError("The ratios must sum up to 1.")

    # Split each input array into train, test, and validation sets
    train_datasets, test_validation_datasets = train_test_split(*arrays, test_size=test_ratio + validation_ratio, random_state=random_state)
    test_datasets, validation_datasets = train_test_split(test_validation_datasets, test_size=validation_ratio / (test_ratio + validation_ratio), random_state=random_state)

    return train_datasets, test_datasets, validation_datasets
    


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


def plot_learning_rate(history,savename=None):
    '''
    Plots the learning rate along the epochs.
    Takes as input the history of the training. ex : history = model.fit(...)
    '''
    from matplotlib import cm
    from matplotlib import pyplot as plt
    import numpy as np
    fig = plt.figure(figsize=(10,5))
    host = fig.add_subplot(111) # host is the main axis
    host.set_yscale('log')
    par = host.twinx()
    all_keys = list(history.history.keys())
    all_keys_acc , all_keys_loss = [key for key in all_keys if 'acc' in key] , [key for key in all_keys if 'loss' in key]
    for ax,name,cmap,lab in zip([host, par],["loss","accuracy"],['autumn','winter'],['Training loss','Accuracy']):
        keys = all_keys_acc if lab == "Accuracy" else all_keys_loss
        ax.set_xlabel("Epochs") ; ax.set_ylabel(lab)
        colors = cm.get_cmap(cmap, 12)
        for i_cmap,key in zip(list(range(len(keys))),keys):
            p, = ax.plot(history.epoch, history.history[key], 
                            color=colors(np.arange(0,1,1/len(keys))[i_cmap]), 
                            # color=colors(*i_cmap),
                            label=key,
                            
                            )
            if i_cmap == 0:
                ax.yaxis.get_label().set_color(p.get_color())
                ax.yaxis.label.set_color(p.get_color())
                ax.tick_params(axis='y', colors=p.get_color())
        ax.legend(labelcolor='linecolor',loc='upper left' if name == "loss" else 'upper right')

        if name == 'loss':
            ax.spines['left'].set_color('red')
            ax.yaxis.label.set_color('red')
            ax.tick_params(axis='y', colors='red', width=5, which='both')
        
    plt.title('Loss and accuracy along epochs')
    plt.savefig(savename+'.png',dpi=300) if savename!= None else None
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
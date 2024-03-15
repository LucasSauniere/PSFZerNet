

# import numpy as np 
# from netCDF4 import Dataset ; import os
# import h5py

# global_path = "/datadec/cppm/sauniere/PSFCraft"
# get_path_data = lambda optics_name : os.path.join(global_path,optics_name,'Datasets')

# class PSF_Dataset:
#     def __init__(self,filename,scale=1):

#         self.name = filename
#         self.scale = scale
#         self.original_psfs = None ; self.original_weights = None
#         self.min_J = 0

#         self.filename_psfs = filename
#         optics_name = filename.split("_")[0]
#         self.filepath = os.path.join(get_path_data(optics_name),filename)
#         if not os.path.exists(self.filepath):
#             raise FileNotFoundError(f"File not found: {self.filepath}")
#         self.file = h5py.File(self.filepath, 'r')

#         self.size_psf = self.file['METADATA']['size_psf'][()]
#         self.N_orders = self.file['METADATA']['n_orders'][()]
#         self.N_psfs = self.file['METADATA']['n_psfs'][()]
#         self.max_J = self.file['METADATA']['max_J'][()]
#         self.budget = self.file['METADATA']['wfe_budget'][()]
#         # print(self.budget,type(self.budget))
#         self.chromatism = self.file['METADATA']['chromatism'][()]

#         if self.chromatism == 'poly':
#             self.sampling_wl = self.file['METADATA']['sampling_wl'][()]
#             self.spectral_types = self.file['METADATA']['spectral_types'][()]
#         else:
#             self.source = self.file['METADATA']['wavelength'][()]

#         self.all_psfs = self.file['DATA']['all_psfs'][()]
#         self.all_weights = self.file['DATA']['all_weights'][()]

#         self.psf_wo_aberration = self.file['METADATA']['PSF_wo_aberration'][()]

#         self.psfs, self.weights = self.all_psfs , self.all_weights

#         if None not in [self.psfs.all(), self.weights.all()]: # then file isn't corrupted or inexistant
#             self.N_psfs = self.psfs.shape[0] if self.psfs.ndim == 3 else None
#         # self.modif_psfs, self.modif_weights = np.zeros(self.psfs.shape), np.zeros(self.weights.shape)
            

#     def normalization(self,X,Y,Y_abs,norm_psf='min_max',norm_weights='max'):
#         '''
#         Normalize the data with different methods and returns normalized_psfs,normalized_weights.
#         By default it is min-max normalization for psfs and max for weights.
#         type = 'none', 'max' , 'min_max' , 'mean' , 'z_score' 
#             - None: This method does not normalize the data.
#             - Max normalization: This method scales the data so that it has a maximum of one.
#             - Min-Max normalization: This method scales the data so that it falls within a range of [0,1].
#             - Mean normalization: This method scales the data so that it has a mean of zero.
#             - Z-Score normalization: This method scales the data so that it has a mean of zero and a standard deviation of one.
#         '''
#         self.norm_psf = norm_psf ; self.norm_weights = norm_weights
#         output = []
#         for count,type,data in zip(range(3),[norm_psf,norm_weights,norm_weights],[X,Y,Y_abs]):
#             normalized_data = np.zeros(data.shape)
#             if type == 'none':
#                 normalized_data = data
#             elif type == 'max':
#                 normalized_data = data/data.max() if count == 0 else data*1e9/max(self.budget)
#             elif type == 'min_max':
#                 normalized_data = (data - data.min()) / (data.max() - data.min())
#             elif type == 'mean':
#                 normalized_data = data - data.mean()
#             elif type == 'z_score':
#                 normalized_data = (data - data.mean()) / data.std()
#             output.append(normalized_data)
#         # self.modif_psfs, self.modif_weights = output
#         return(output)
        
#     def preprocess(self,noise=None):
#         '''
#         Preprocess the data by resizing the images and normalizing them.
#         noise : int, SNR value for the noisy data
#         '''
#         print("Beginning preprocessing...")

#         psfs,weights = self.psfs, self.weights[:,1:]
#         # img_size = self.img_size
#         # print('Before resizing : ',psfs.shape)

#         self.X = psfs ; self.Y = weights
#         if noise!=None:
#             self.X_noisy = self.noisy_data(SNR=noise)
#         else : 
#             self.X_noisy = np.zeros(self.X.shape)

#         # Avoid symmetries issues with weights 
#         sym_orders = [4, 5, 6, 11, 12, 13, 14, 15, 22, 23, 24, 25, 26, 27, 28, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, \
#                         80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 107, 108, 109, 110, 1101, 112, 113, 114, 115, 116, 117, 118, 119, 120]
#         # Given in Noll index, the defocus is the first symmetric order at 3 (in Python its index is 2), then :
#         sym_orders = [i-self.min_J for i in sym_orders] 
        
#         def sym_to_abs(weights,minJ=1):
#             weights_abs = np.copy(weights)
#             for i in range(weights.shape[0]):
#                 for j in range(weights.shape[1]):  
#                     if j+minJ in sym_orders : 
#                         weights_abs[i,j] = np.abs(weights[i,j])
#             return weights_abs

#         self.Y_abs = sym_to_abs(self.Y)

#         # Normalization of the PSFs
#         self.X_N, self.Y_N, self.Y_abs_N = self.normalization(self.X,self.Y,self.Y_abs,norm_psf='min_max',norm_weights='max')
        
#         # self.x_train,self.x_test,self.y_train,self.y_test = train_test_split(self.X,self.Y_abs,test_size=0.2,random_state=1)

#         self.N_orders = self.Y.shape[1]

#         print('Preprocessing done !')

#         return self.X_N, self.Y_N, self.Y_abs_N

        # return x_train, y_train, x_test, y_test 

#     def noisy_data(self,SNR = 5):
#         X_noisy = arrs_add_noise(self.X,SNR)
#         return X_noisy
    
# def arrs_add_noise(arrays,SNR):
#     """
#     Adds random noise to each image resulting in a required SNR.
#     """
#     noisy_arrays = np.zeros(arrays.shape)
#     for i in range(arrays.shape[0]):
#         noisy_arrays[i] = add_noise(arrays[i],SNR)
#     return(noisy_arrays)

# def noise(array,SNR):
#     """
#     Adds random noise to each image resulting in a required SNR.
#     """
#     noisy_array = array + SNR * np.random.normal(
#         loc=0.0, scale=1.0, size=array.shape
#     )
#     return np.clip(noisy_array, 0.0, 1.0)
    

# def split_data(*arrays, train_ratio=0.7, test_ratio=0.2, validation_ratio=0.1,random_state=1):
#     """
#     Split arrays or matrices into random train, test and validation subsets
#     Parameters
#     ----------
#     *arrays : sequence of indexables with same length / shape[0]
#         Allowed inputs are lists, numpy arrays, scipy-sparse
#         matrices or pandas dataframes.
#     train_ratio : float, optional (default=0.7)
#     test_ratio : float, optional (default=0.2)
#     validation_ratio : float, optional (default=0.1)
#     random_state : int, RandomState instance or None, optional (default=1)
#         If int, random_state is the seed used by the random number generator;
#         If RandomState instance, random_state is the random number generator;
#         If None, the random number generator is the RandomState instance used
#         by `np.random`.
#     Returns
#     -------
#     splitting : list, length=3 * len(arrays)
#         List containing train-test-validation split of inputs.
#     Examples
#     --------
#     >>> import numpy as np
#     >>> from sklearn.model_selection import train_test_split
#     >>> X, y = np.arange(10).reshape((5, 2)), range(5)
#     >>> X
#     array([[0, 1],
#            [2, 3],
#            [4, 5],
#            [6, 7],
#            [8, 9]])
#     >>> list(y)
#     [0, 1, 2, 3, 4]
#     >>> X_train, X_test, X_validation, y_train, y_test, y_validation = \
#     ...     train_test_split(X, y, train_ratio=0.7, test_ratio=0.2, validation_ratio=0.1,random_state=1)
#     >>> X_train
#     array([[4, 5],
#            [0, 1],
#            [6, 7]])
#     >>> y_train
#     [2, 0, 3]
#     >>> X_test
#     array([[2, 3]])
#     >>> y_test
#     [1]
#     >>> X_validation
#     array([[8, 9]])
#     >>> y_validation
#     [4]
#     >>> train_test_split(y, shuffle=False)
#     [[0, 1, 2], [3, 4]]
#     """
    
#     from sklearn.model_selection import train_test_split
#     if round(sum([train_ratio, test_ratio, validation_ratio]),9) != 1.0:
#         raise ValueError("The ratios must sum up to 1.")

#     splitted_arrays = train_test_split(*arrays, test_size=1 - train_ratio,random_state=random_state)
#     train , test = splitted_arrays[::2], splitted_arrays[1::2]
#     if validation_ratio != 0.:
#         splitted_arrays = train_test_split(*train, test_size=test_ratio/(test_ratio + validation_ratio),random_state=random_state)
#         validation , train = splitted_arrays[::2], splitted_arrays[1::2]
#         return train, test, validation
#     else:
#         return train, test
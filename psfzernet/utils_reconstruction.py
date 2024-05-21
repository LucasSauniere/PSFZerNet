
from psfcraft import psfcraft_core 
from psfcraft import utils as psfcraft_utils
import numpy as np

import multiprocessing

class PSF_Reconstruction:
    """
    This class requires to have psfcraft module installed.
    It works only if reader is using default normalization.
    """
    def __init__(self, reader):
        self.reader = reader
        # func_obj = getattr(psfcraft_core, reader.optics_name)
        from psfcraft.utils import PSF_Generator as generator
        
        OPTICS_NAME_DEFAULT = reader.optics_name
        OPTICS_VERSION_DEFAULT = reader.optics_version

        OPTICS_PRIMARY_RADIUS = 0.5 # Meters
        OPTICS_SECONDARY_RADIUS = 0.1 # Meters

        SIZE_PSF = reader.size_psf
        N_PSFS = reader.n_psfs
        WFE_BUDGET = [0.] * reader.n_orders

        SOURCE_DEFAULT = reader.source
        CHROMATISM = 'mono'
        
        FILTER_DEFAULT = None
        SAMPLING_WL_DEFAULT = None

        self.generator = generator(optics_name = OPTICS_NAME_DEFAULT,
                                    optics_version = OPTICS_VERSION_DEFAULT,
                                    optics_primary_radius = OPTICS_PRIMARY_RADIUS,
                                    optics_secondary_radius = OPTICS_SECONDARY_RADIUS,

                                    size_psf = SIZE_PSF,
                                    N_psfs = N_PSFS,
                                    wfe_budget = WFE_BUDGET,
                                    
                                    source = SOURCE_DEFAULT, 
                                    chromatism = CHROMATISM,

                                    filter = FILTER_DEFAULT, 
                                    sampling_wl = SAMPLING_WL_DEFAULT 
                                    )
    def normalize_coefs(self,coefficients):
        return coefficients/max(self.reader.wfe_budget)*1e9
    
    def denormalize_coefs(self,coefficients):
        return coefficients*max(self.reader.wfe_budget)*1e-9
    
    def normalize_psf(self,psf,which='X'):
        try : 
            dict = self.reader.dict_min_max_mean_std[which]
            mini,maxi,mean,std = dict['min'],dict['max'],dict['mean'],dict['std']
        except :
            raise ValueError('which must be one of the following : X , X_noisy , Y , Y_abs')
        return psf*(maxi-mini)+mini
    
    def denormalize_psf(self,psf,which='X'):
        try : 
            dict = self.reader.dict_min_max_mean_std[which]
            mini,maxi,mean,std = dict['min'],dict['max'],dict['mean'],dict['std']
        except :
            raise ValueError('which must be one of the following : X , X_noisy , Y , Y_abs')
        return psf*(maxi-mini)+mini
    
    # Make a function that takes either normalize_coefs, denormalize_coefs or normalize_psf, 
    # denormalize_psf and makes this function work for arrays of an additionnal dimension.
    # For example, denormalize_psfs loops on the first dimension of the array and uses denormalize_psf on each array : 
    # STILL NEED TO BE IMPLEMENTED 

    def reconstruct_psf(self, coefficients,oversampled=False,maximum_index=None):
        """
        Single version of the reconstruction, produces a normalized psf using normalized coefficients.
        """
        denormalized_coefficients = self.denormalize_coefs(coefficients)
        if maximum_index != None:
            denormalized_coefficients = denormalized_coefficients[:maximum_index+1]
        # Insert a 0 at the beginning of the coefficients as the normalized coefficients don't contain any piston coefficient (equal to 0).
        denormalized_coefficients = np.insert(denormalized_coefficients,0,0)
        # Set a maximum index for reconstruction
        maximum_index = maximum_index if maximum_index is not None else self.reader.max_J
        _ , oversampled_psf , sampled_psf = self.generator.simulate_single_psf(wfe_budget=denormalized_coefficients,
                                                                               source = self.reader.source,
                                                                            #    sampling_wl=self.reader.sampling_wl
                                                                               )
        return oversampled_psf if oversampled else sampled_psf
    
    # def reconstruct_psfs(self,coefficients,oversampled=False,maximum_index=None):
    #     """
    #     Coefficients can be of shape (num_samples,N_orders)
    #     """
    #     psfs = np.zeros((coefficients.shape[0],self.reader.size_psf,self.reader.size_psf))
    #     for i in range(coefficients.shape[0]):
    #         psfs[i] = self.reconstruct_psf(coefficients[i],oversampled=oversampled,maximum_index=maximum_index)
    #     return psfs

    def reconstruct_psfs_paral(self,coefficients,oversampled=False,maximum_index=None):
        """
        Coefficients can be of shape (num_samples,N_orders)
        """
        psfs = np.zeros((coefficients.shape[0],self.reader.size_psf,self.reader.size_psf))
        for i in range(coefficients.shape[0]):
            psfs[i] = self.reconstruct_psf(coefficients[i],oversampled=oversampled,maximum_index=maximum_index)
        return psfs
    
    # DOESNT WORK BECAUSE CANT PICKLE LOCAL OBJECT
    # def reconstruct_psfs_all_indexes(self,psfs,coefficients,oversampled=False):

    #     def compute_errors(index):
    #         psfs_sims = [self.reconstruct_psf(coefficients=coefficients[index],
    #                                     oversampled=False,maximum_index=i) for i in range(coefficients.shape[1])]
    #         errors = [np.std((psf-self.denormalize_psf(psfs[index],'X'))) for psf in psfs_sims]
    #         return errors

    #     # Use multiprocessing.Pool to parallelize the processing
    #     pool = multiprocessing.Pool(processes=multiprocessing.cpu_count())  # Use all available CPU cores
    #     results = pool.map(compute_errors, range(coefficients.shape[1]))
    #     pool.close()

    #     # Results should be of shape : np.zeros((coefficients.shape[1],coefficients.shape[0],self.reader.size_psf,self.reader.size_psf))
    #     return results
    


###################################################### PSFS RECONSTRUCTION EVALUATION ######################################################
# 1st method : pixel-wise difference
def pixel_wise_difference(psf1, psf2):
    # Assuming psf1 and psf2 are numpy arrays of the same shape
    difference = np.abs(psf1 - psf2)
    norm = np.linalg.norm(difference)
    return norm

# 2nd method : feature-based comparison
def extract_histogram(image):
    hist, _ = np.histogram(image.ravel(), bins=256, range=(0, 256))
    return hist

def feature_based_comparison(psf1, psf2):
    hist1 = extract_histogram(psf1)
    hist2 = extract_histogram(psf2)
    distance = np.linalg.norm(hist1 - hist2)
    return distance

# 3rd method : superposition principle
def superposition_principle(psf1, psf2):
    # Implement superposition principle here
    # Combine psf1 and psf2 to create a new PSF
    # Compare the new PSF with the original PSFs
    pass


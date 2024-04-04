
from psfcraft import psfcraft_core 
from psfcraft import utils as psfcraft_utils
import numpy as np

# Using PSFCraft and the PSF_Reader class, create a class PSF_Reconstruction that can be used to reconstruct the PSF from the coefficients.
        
# class PSF_Reconstruction:
#     def __init__(self, reader):
#         self.reader = reader
#         func_obj = getattr(psfcraft_core, reader.optics_name)
        
#         OPTICS_PRIMARY_RADIUS = 0.5
#         OPTICS_SECONDARY_RADIUS = 0.1        

#         self.optics_class = func_obj(name = reader.optics_name,
#                                     version = reader.optics_version,
#                                     primary_radius = OPTICS_PRIMARY_RADIUS,
#                                     secondary_radius = OPTICS_SECONDARY_RADIUS,
#                                     size_psf = reader.size_psf,
#                                     # N_psfs = reader.N_psfs,
#                                     wfe_budget = [0.],
#                                     )

#     def reconstruct_psf(self, coefficients):
#         """
#         Single version of the reconstruction.
#         """
#         self.optics_class.wfe_coefficients = coefficients
#         psf = self.optics_class.calc_psf(monochromatic=self.reader.source)
#         return psf

#     def reconstruct_psfs(self,coefficients):
#         """
#         Coefficients can be of shape (num_samples,N_orders)
#         """
#         psfs = np.zeros((coefficients.shape[0],self.reader.size_psf,self.reader.size_psf))
#         for i in range(coefficients.shape[0]):
#             psfs[i] = self.reconstruct_psf(coefficients[i])
#         return psfs


class PSF_Reconstruction:
    """
    This class requires to have psfcraft module installed.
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
        
    def reconstruct_psf(self, coefficients,oversampled=False):
        """
        Single version of the reconstruction.
        """
        denormalized_coefficients = coefficients*max(self.reader.wfe_budget)*1e-9
        _ , oversampled_psf , sampled_psf = self.generator.simulate_single_psf(wfe_budget=denormalized_coefficients,
                                                                               source = self.reader.source,
                                                                            #    sampling_wl=self.reader.sampling_wl
                                                                               )
        return oversampled_psf if oversampled else sampled_psf
    
    def reconstruct_psfs(self,coefficients,oversampled=False):
        """
        Coefficients can be of shape (num_samples,N_orders)
        """
        psfs = np.zeros((coefficients.shape[0],self.reader.size_psf,self.reader.size_psf))
        for i in range(coefficients.shape[0]):
            psfs[i] = self.reconstruct_psf(coefficients[i],oversampled=oversampled)
        return psfs
    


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


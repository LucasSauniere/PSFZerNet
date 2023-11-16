import numpy as np 

# Read aberrations from a file, convert to title case, and skip the first line
list_aberrations = [line.title() for line in open("../data/names_polynomials.txt", "r").read().splitlines()][1:]

# Synthesize aberration names
def synth_aberration(aberration):
    replacements = {'Vertical': 'V.', 'Horizontal': 'H.', 'Oblique': 'Ob.', 'Primary': '1st', 'Secondary': '2nd', 'Tertiary': '3rd', 'Quaternary': '4th', 'Astigmatism': 'Astig.', 'Coma': 'Coma', 'Trefoil': 'Trefoil', 'Spherical': 'Sph.', 'Quadrafoil': 'Quadrafoil'}
    return ''.join(replacements.get(word, word) for word in aberration.split())

# Create a list of shortened aberration names
list_aberrations_short = [synth_aberration(abb) for abb in list_aberrations]


def nm_to_ansi(n, m):
    """
    Find the ansi index i related to the list of radial order n and azimuthal order m.

    Parameters:
        n,m (list): The radial and azimuthal orders of the Zernike polynomial

    Returns:
        int: i values
    """
    i = 0.5*(n*(n+2)+m)
    return i

def noll_to_nm(j):
    """
    Find the [n,m] list giving the radial order n and azimuthal order
    of the Zernike polynomial of Noll index j.
    Parameters:
        j (int): The Noll index for Zernike polynomials
    Returns:
        list: n, m values
    """
    n = int((-1. + np.sqrt(8 * (j - 1) + 1)) / 2.)
    m = int(((j - n * (n + 1) / 2.) + n % 2) / 2.) * 2 - n % 2
    if m != 0:
        m *= -1 if j % 2 != 0 else 1
    return [n, m]


def nm_to_noll(n, m):
    """
    Convert Zernike polynomial indices (n, m) to Noll's index.
    Parameters:
    - n (int): Radial index
    - m (int): Azimuthal index
    Returns:
    - int: Noll's index
    """
    return n * (n + 1) // 2 + abs(m) + (0 if (m > 0 and n % 4 in {0, 1}) or (m < 0 and n % 4 in {2, 3}) else 1)


def sci_not(number,n_digits=3):
    '''
    Convert a number to scientific notation with n_digits including those before and after the comma.
    '''
    import re 
    char = "{:e}".format(number)[1:] if number < 0 else "{:e}".format(number)
    result = re.findall('(.*)e', char)[0][:n_digits+1]+'e'+re.findall('e(.*)', char)[0]
    result = '-'+result if number < 0 else result
    return result


# Maybe it would be interesting to make a function that checks if there exists a dataset with some required parameters.



from netCDF4 import Dataset ; import os

class PSF_Dataset:
    # def __init__(self,filename,scale=1):
    def __init__(self,img_size,name,scale=1):
        self.name = name
        path = path_train if 'train' in name else (path_test if 'test' in name else (path_mono if 'mono' in name else path_poly))
        path = os.path.join(path, 'zernike') if 'zern' in name else os.path.join(path, 'ldhd')
        self.path = path
        self.img_size = img_size # This is the desired resolution of the images
    
        # if 'j' in self.name:
        #     self.min_J = int(re.findall('j(.*)_J', self.name)[0])
        # else : 
        #     self.min_J = 1

        # try : 
        #     self.max_J = int(re.findall('J(.*)_B', self.name)[0]) # New version of the files 
        # except :
        #     self.max_J = int(re.findall('J(.*)\.nc', self.name)[0]) # Old version of the files

        self.scale = scale
        self.original_psfs = None ; self.original_weights = None
        self.psfs, self.weights = self.read_database()
        if None not in [self.psfs.all(), self.weights.all()]: # then file isn't corrupted or inexistant
            self.N_psfs = self.psfs.shape[0] if self.psfs.ndim == 3 else None
        # self.modif_psfs, self.modif_weights = np.zeros(self.psfs.shape), np.zeros(self.weights.shape)

    def read_database(self):
        '''
        Read the database and returns all attributes from this dataset.
        '''
        if self.name in os.listdir(self.path):
            # print("Reading BDD...")
            try : 
                ncfile = Dataset(os.path.join(self.path,self.name),mode='r') 

                step = int(1/self.scale) # To extract only a part of the database respecting the scale.
                weights = ncfile.variables['all_weights'][::step]
                psfs = ncfile.variables['all_psfs'][::step]
                # weights = weights[:1-self.min_J,:,:1-self.min_J]
                # psfs = psfs[:1-self.min_J,:,:,:] # Remove the last empty psfs because of initiation different from 1

                import ast
                try : 
                    self.budget = np.array(ast.literal_eval(ncfile.budget))
                except :
                    self.budget = None
                # try : 
                #     self.min_J = int(ncfile.min_J)
                # except :
                #     self.min_J = None

                self.min_J = 1

                try : 
                    self.max_J = int(ncfile.max_J)
                except :
                    self.max_J = None

                try : 
                    self.computer = ncfile.computer
                except :
                    self.computer = None

                try : 
                    self.pluri = ncfile.pluri 
                except :
                    self.pluri = None

                try : 
                    self.npix = int(ncfile.npix) # number of pixels for each psf in the database
                except :
                    self.npix = None

                if self.npix is None:
                    self.npix = psfs.shape[1]
                ncfile.close()

                self.budget_wfe_m = self.budget*1e-9
                self.max_budget = np.max(self.budget_wfe_m)

                print("The dataset has been successfully imported.")

                return psfs,weights
            
            except : 
                print('Error while reading the BDD.')
                return None,None
        else : 
            print("Can't read the BDD, it doesn't exist.")
            # sys.exit("Can't read the BDD, it doesn't exist.") 
            return None,None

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
                normalized_data = data/data.max() if count == 0 else data*1e9/max(self.budget)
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

        psfs,weights = self.psfs, self.weights[:,1:]
        img_size = self.img_size
        # print('Before resizing : ',psfs.shape)

        # Resizing the images to the desired size before normalization
        # if self.img_size != self.npix:
        #     psfs_resized = tf.image.resize(np.expand_dims(psfs, axis=-1), (img_size,img_size)).numpy().reshape(self.N_psfs,img_size,img_size)
        #     # Do the same thing as above but using numpy
        #     psfs_resized = np.array([resize(psfs[i], (img_size,img_size)) for i in range(self.N_psfs)])
        # else :
        #     psfs_resized = psfs

        # print('After resizing : ',psfs_resized.shape)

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
        
        # self.x_train,self.x_test,self.y_train,self.y_test = train_test_split(self.X,self.Y_abs,test_size=0.2,random_state=1)

        self.N_orders = self.Y.shape[1]

        print('Preprocessing done !')

        return self.X_N, self.X_noisy_N, self.Y_N, self.Y_abs_N

        # return x_train, y_train, x_test, y_test 

    def noisy_data(self,SNR = 5):
        X_noisy = arrs_add_noise(self.X,SNR)
        return X_noisy
    
def arrs_add_noise(arrays,SNR):
    """
    Adds random noise to each image resulting in a required SNR.
    """
    noisy_arrays = np.zeros(arrays.shape)
    for i in range(arrays.shape[0]):
        noisy_arrays[i] = add_noise(arrays[i],SNR)
    return(noisy_arrays)

def noise(array,SNR):
    """
    Adds random noise to each image resulting in a required SNR.
    """
    noisy_array = array + SNR * np.random.normal(
        loc=0.0, scale=1.0, size=array.shape
    )
    return np.clip(noisy_array, 0.0, 1.0)
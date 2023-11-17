
import numpy as np

############################### ZERNIKE POLYNOMIALS VOCABULARY ##########################################


# Read aberrations from a file, convert to title case, and skip the first line
list_aberrations = [line.title() for line in open("../data/names_polynomials.txt", "r").read().splitlines()][1:]

# Synthesize aberration names
def synth_aberration(aberration):
    replacements = {'Vertical': 'V.', 'Horizontal': 'H.', 'Oblique': 'Ob.', 'Primary': '1st', 'Secondary': '2nd', 'Tertiary': '3rd', 'Quaternary': '4th', 'Astigmatism': 'Astig.', 'Coma': 'Coma', 'Trefoil': 'Trefoil', 'Spherical': 'Sph.', 'Quadrafoil': 'Quadrafoil'}
    return ''.join(replacements.get(word, word) for word in aberration.split())

# Create a list of shortened aberration names
list_aberrations_short = [synth_aberration(abb) for abb in list_aberrations]

############################### ZERNIKE POLYNOMIALS CONVERSIONS ##########################################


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


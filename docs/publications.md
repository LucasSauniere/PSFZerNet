# Publications

## SPIE 2024

**Decoding Optical Aberrations of Low-Resolution Instruments from PSFs:
Machine Learning and Zernike Polynomials Perspectives**

L. Saunière, W. Gillard, J. Zoubian  
*SPIE Astronomical Telescopes + Instrumentation 2024*, Yokohama, Japan, June 2024.  
Proceedings volume 13092, pp. 130923I.  
DOI: [10.1117/12.3018334](https://doi.org/10.1117/12.3018334)  
HAL: [hal-04692873](https://hal.science/hal-04692873v1)

### Abstract

We explore a way to extract Zernike coefficients from low-resolution PSF images
using a neural network model. The goal is to obtain accurate reconstructions of
instrumental responses even with under-sampled PSFs.

The model was trained on 100,000 monochromatic PSFs simulated with POPPY over a
Newtonian telescope (D = 1 m, secondary = 0.2 m, pixel scale = 0.05″/pixel,
32×32 pixels). The ZerNet model is based on the Inception architecture with
three parallel convolutional blocks, trained with Adam (lr = 0.001) over 40
epochs using MSE loss.

The model achieved 95.34 % accuracy at 1000 nm. The median PSF reconstruction
error (Frobenius norm) decreased monotonically with increasing Zernike order,
demonstrating the value of higher-order coefficients.


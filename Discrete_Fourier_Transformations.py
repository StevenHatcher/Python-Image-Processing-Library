from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

# 2D Inverse Descrete Fourier Transformation: Convert from frequency domain to time domain.
def TwoD_IDFT(frequency_matrix):
    frequency_matrix = np.asarray(frequency_matrix, dtype=np.complex128)
    M, N = frequency_matrix.shape
    frequency_matrix_conj = np.conj(frequency_matrix)
    MNf = TwoDDft(frequency_matrix_conj)
    
    conjugate = np.conj(MNf)
    time_domain_matrix = conjugate / (M * N)
    
    #time_domain_matrix.imag = 0 # set imaginary values to 0
    time_domain_matrix_real = np.real(time_domain_matrix)
    
    result_normalized = (time_domain_matrix_real - time_domain_matrix_real.min())/(time_domain_matrix_real.max() - time_domain_matrix_real.min())
    result_normalized = (result_normalized * 255).astype(np.uint8)
    Image.fromarray(result_normalized).save("time_domain_result2.png")
    return time_domain_matrix_real
    

# 2D Discrete Fourier Transformation (DFT) using 1D DFT: Convert from time domain to frequency domain
def TwoDDft(InputMatrix):
    
    M, N = InputMatrix.shape # InputMatrix is an M x N matrix of integers 0-255
    IntermediateMatrix = np.empty((M, N), dtype=np.complex128) # IntermediateMatrix = Create an M x N matrix of complex numbers
    
    # Apply 1D DFT to each row
    for row_index in range(M):
        row_vector = InputMatrix[row_index, :] # Extract current row
        transformed_row = OneDDft(row_vector) # Apply 1D DFT to the row
        IntermediateMatrix[row_index, :] = transformed_row # Store result in intermediate matrix
        
    # Apply 1D DFT to each column of the intermediate matrix
    OutputMatrix = np.empty((M, N), dtype=np.complex128) # M x N matrix of complex numbers
    
    # FOR each col_index from 0 to N-1:
    for col_index in range(N):
        col_vector = IntermediateMatrix[:, col_index] # Extract current column
        transformed_col = OneDDft(col_vector) # Apply 1D DFT to the column
        OutputMatrix[:, col_index] = transformed_col # Store the result in output matrix
    return OutputMatrix # M x N matrix of complex numbers

# 1D Discrete Fourier Transformation
def OneDDft(InputVector):
    # InputVector is a 1D array of complex numbers of length L
    L = len(InputVector) # Length of InputVector
    # OutputVector = Create an array of L complex numbers, initialized to zero
    OutputVector = np.zeros(L, dtype=np.complex128)
    # FOR k from 0 to L-1:
    for k in range(L):
        # FOR n from 0 to L-1:
        for n in range(L):
            # // DFT formula: X[k] = sum(x[n] * exp(-2*pi*i*k*n/L))
            exponent = -2j * np.pi * k * n / L
            OutputVector[k] = OutputVector[k] + (InputVector[n] * np.exp(exponent))
    
    return OutputVector # 1D array of complex numbers of length L
    
# Perform a log transformation and visualize the power spectrum of the frequency domain function.
def visualize_power_spectrum(InputMatrix, name):
    # Computing the squared magnitude of the complex Fourier coefficients as the square of the real part plus the square of the imaginary part for every coefficient
    squared_magnitude = np.real(InputMatrix) ** 2 + np.imag(InputMatrix) ** 2
    # Applying the log transform to the squared magnitude.
    log_transformed = np.log1p(squared_magnitude)
    log_shifted = np.fft.fftshift(log_transformed)
    # Normalizing the resulting intensities (shift and scale) to the range [0,255].
    log_shifted_min = log_shifted.min()
    log_shifted_max = log_shifted.max()
    log_normalized = (log_shifted - log_shifted_min) / (log_shifted_max - log_shifted_min)
    log_normalized = (log_normalized * 255).astype(np.uint8)
    # plt.imshow(log_normalized, cmap='gray', vmin=0, vmax=255)
    Image.fromarray(log_normalized).save(f"{name}.png")
    return log_normalized


 
image = Image.open("image.png").convert("L")
image = image.resize((256, 256), Image.BILINEAR)
matrix = np.array(image, dtype=np.float64)
fourier_transformed = TwoDDft(matrix)
visualize_power_spectrum(fourier_transformed, "power_spectrum")

noise_image = Image.open("noise.png").convert("L").resize((256,256), Image.BILINEAR)
noise_array = np.array(noise_image, dtype=np.float64)
fourier = TwoDDft(noise_array)
visualize_power_spectrum(fourier, "spectrum_noise")

time_domain_result = TwoD_IDFT(fourier_transformed)

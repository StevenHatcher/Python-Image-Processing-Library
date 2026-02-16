from PIL import Image
import numpy as np
import cv2 as cv
import math

# Helper function to normalize the pixel intensity levels between 0 and 254 (inclusive).
def normalize_array(array):
    arr = np.asarray(array, dtype=np.float64)
    mn = arr.min()
    mx = arr.max()
    if mx == mn:
        return np.zeros_like(arr, dtype=np.uint8)
    return ((arr - mn) / (mx - mn) * 255).astype(np.uint8)


# 3x3 Directional Sobel operator kernels
sobel_horizontal = np.array([[-1, 0, 1], 
                             [-2, 0, 2],
                             [-1, 0, 1]])
    
sobel_vertical = np.array([[-1, -2, -1], 
                            [0, 0, 0],
                            [1, 2, 1]])

gaussian_bluerkernel = np.array([[1/9, 1/9, 1/9], 
                            [1/9, 1/9, 1/9],
                            [1/9, 1/9, 1/9]])


# Function to perform 2D convolution with given image and kernel
def convolution(image_array, kernel, normalize=True):
    
    image_height, image_width =  image_array.shape # get the dimensions of the given image
    convolution_array = np.zeros((image_height, image_width), dtype=np.float64)
    
    kernel_height, kernel_width =  kernel.shape # Get the kernel dimensions
    
    #Calculate the padding needed to center the kernel on every pixel of the image
    padding_x = math.floor(kernel_width / 2)
    padding_y = math.floor(kernel_height / 2)

    # Since the template's origin is its center, we need padding around the image (1/2 of the templates height on both top and bottom, same for width on sides)
    image_padded = np.pad(image_array, pad_width=((padding_y, padding_y), (padding_x, padding_x)), mode = 'constant', constant_values = 0)
    
    # flip the kernel
    rotated_kernel = np.rot90(kernel, k=2)
    
    for y in range(image_height):
        for x in range(image_width):
            section = image_padded[y:y + kernel_height, x:x + kernel_width] # numpy array slicing (returns section of the image that we are currently comparing the template to)
            convolution_array[y, x] = np.sum(rotated_kernel * section)
    
    if normalize:
        return normalize_array(convolution_array)
    else:    
        return convolution_array
            
            
# Sharpen the image using the Laplacian kernel and given sharpness coefficient.
def laplacian_sharpen(image_array, sharpness_coefficient):  
    laplacian_kernel = np.array([[0, -1, 0], 
                                [-1, 4, -1],
                                [0, -1, 0]], dtype=np.float32)

    sharpened_edges = convolution(image_array, laplacian_kernel, False) # Get the sharpened edges using convolution w/ laplacian kernel
    sharpened_edges *= sharpness_coefficient #multiply them by the given coefficient
    sharpened_array = image_array.astype(np.float32) + sharpened_edges # add the edges back to the original image
    sharpened_array = np.clip(sharpened_array, 0, 255).astype(np.uint8) # Return the array to 8bit
    
    return sharpened_array, sharpened_edges


    
# get the image
img_array = np.array(Image.open("image.png").convert("L"), dtype = np.uint8)

# Extract horizontal edges using respective Sobel kernel
horizontal_edges = convolution(img_array, sobel_horizontal, normalize=False)
Image.fromarray(normalize_array(horizontal_edges)).save("horizontal_sobel_convolution.png")

# Extract vertical edges using respective Sobel kernel
vertical_edges = convolution(img_array, sobel_vertical, normalize=False)
Image.fromarray(normalize_array(vertical_edges)).save("vertical_sobel_convolution.png")


# Get the magnitude of the gradient: √(𝑔𝑥^2+𝑔𝑦^2) and normalize it
gradient_magnitude = np.sqrt(vertical_edges ** 2 + horizontal_edges ** 2)
gradient_magnitude_normalized = normalize_array(gradient_magnitude)
Image.fromarray(gradient_magnitude_normalized).save("gradient_magnitude.png")

# Apply binary threshold at intensity level 127
gradient_threshold = np.where(normalize_array(gradient_magnitude_normalized) < 128, 0, 255).astype(np.uint8)
Image.fromarray(gradient_threshold).save("gradient_threshold.png")

image_array = np.array(Image.open("image2.png").convert("L"), dtype = np.uint8)
for coefficient in [2, 2.5, 5, 7, 10, 25, 50, 100]: # best is 5. Starts looking bad at 10, terrible by 25.
    result, edges = laplacian_sharpen(image_array, coefficient)
    Image.fromarray(result).save(f"laplacian_{coefficient}.png")
    result2, edges2 = laplacian_sharpen(image_array, coefficient)
    Image.fromarray(result2).save(f"./output/laplacian_{coefficient}.png")
    

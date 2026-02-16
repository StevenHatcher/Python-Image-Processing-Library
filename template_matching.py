from PIL import Image
import numpy as np
import math

# Helper function to normalize the pixel intensity levels between 0 and 254 (inclusive).
def normalize_array(array):
    arr = np.asarray(array, dtype=np.float64)
    mn = arr.min()
    mx = arr.max()
    if mx == mn:
        return np.zeros_like(arr, dtype=np.uint8)
    return ((arr - mn) / (mx - mn) * 255).astype(np.uint8)


# Detect and highlight all areas in given image where the template image occurs using cross correlation.
def template_match(image, template):

    image_height, image_width =  image.shape # get the dimensions of the image image
    # image_array = np.where(image_array < 128, 0, 255).astype(np.uint8)

    
    template_height, template_width = template.shape # get the dimensions of the thee image
    template = 255 - template # Invert thee image

    # find the center of the template / kernal
    padding_x = math.floor(template_width / 2)
    padding_y = math.floor(template_height / 2)

    # Since the template's origin is its center, we need padding around the image (1/2 of the templates height on both top and bottom, same for width on sides)
    image_array_padded = np.pad(image, pad_width=((padding_y, padding_y), (padding_x, padding_x)), mode = 'constant', constant_values = 0)
    
    template_count = template_height * template_width
    # template_mean = np.sum(thee_array) / template_pixels
    template_mean = np.mean(template)
    normalized_template = template - template_mean
    # template_sd = math.sqrt(sum(sq(thee_array - template_mean) / template_pixels))
    template_sd = np.std(template)
    if template_sd == 0: 
        template_sd = 1
    
    correlation_array = np.zeros((image_height, image_width), dtype=np.int64)
    
    # Calculate the correlation values for every pixel in the Donne image
    for y in range(image_height):
        for x in range(image_width):
            # Get the current section and calculate its mean and standard deviation
            section = image_array_padded[y:y + template_height, x:x + template_width] # numpy array slicing (returns section of image that we are currently comparing the template to)
            section_mean = np.mean(section)
            section_sd = np.std(section)
            if section_sd == 0:
                section_sd = 1
            # I'm using the normaliztion formula from the slides, and pulling 1/ (template standard deviation * image standard deviation) out of the summation
            normalized_section = section - section_mean
            
            summation = np.sum(normalized_template * normalized_section)
            denominator = template_count * template_sd * section_sd
            correlation_value = summation / denominator
            correlation_array[y, x] = correlation_value
            
    min_value = np.min(correlation_array)
    max_value = np.max(correlation_array)

    # if the min and max are the same, we need to avoid dividing byy 0
    if max_value != min_value:
        normalized_array = ((correlation_array - min_value) / (max_value - min_value) * 255).astype(np.uint8)
    else:
        normalized_array = np.zeros_like(correlation_array,  dtype=np.uint8)

    return normalized_array

# image_array = np.array(Image.open("image").convert("L"), dtype = np.uint8) PASS IMAGE ARRAY OBJECTS
# template_array = np.array(Image.open("template.png").convert("L"), dtype = np.uint8)
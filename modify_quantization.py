from PIL import Image
import numpy as np

# Reduce the quantization level of the given image using bitwise masking.
# quantization_levels = [128, 64, 32, 16]
def modifyQuantization(new_level, shaped_image_array):
    # Get the mask given the new bits amount
    match new_level:
        case 128:
            quantization_mask = 0b11111110 # use 0b to conver values to binary
        case 64:
            quantization_mask = 0b11111100
        case 32:
            quantization_mask = 0b11111000
        case 16:
            quantization_mask = 0b11110000
        case 1:
            quantization_mask = 0b00000001
    
    # For each value in the array, update the number of bits to the given new quantization
    output_array = np.zeros((256, 256), dtype = np.uint8)
    for y in range(256):
        for x in range(256):
            og_value = shaped_image_array[y, x] # Temp variable to store the origianl value - to avoid messing up the original array 
            new_value = og_value & quantization_mask # Use bitwise AND to set a mask (every bit in the mask is 1, EXCEPT the one to change)
            output_array[y, x] = new_value
    
    
    # bitmap = Image.fromarray(output_array)
    # bitmap.save(f'image_name')      
    return output_array
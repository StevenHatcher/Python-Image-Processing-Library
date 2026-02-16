import numpy as np
import math

# Resample using the Nearest Neighbour method:
# When resampling, pixel positions won't align perfectly between the original and resampled image, so we can find the nearest *relative* pixel in the original and use its intensity level.
def nearestNeighbour(name, shaped_image_array, original_dimensions, new_dimensions ):
    og_width, og_height = original_dimensions
    new_width, new_height = new_dimensions  
    
    # Create an output array for the larger image, fill with zeroes as safe default.
    output_array = np.zeros((new_height, new_width), dtype = np.uint8)
    
    # Calculate the dimensional ratios between the old and new photos 
    width_ratio =  og_width / new_width
    height_ratio = og_height / new_height
    
    # Map each of the pixels in the new map to the nearest pixel in the old image (Note: Swap x and y in nested loop, since we want to loop through every "x-in-the-y" before moving onto the next row.)
    for new_y in range(new_height):
        for new_x in range(new_width):
            # Calculate the position of the associated pixel (from the original image) using the ratios and current loop iterators
            associated_x = int(width_ratio * new_x)
            associated_y = int(height_ratio * new_y)
            # [n & m values] but [n-1 & m-1] are the greatest indices of the 2D array. If value greater than array length, just reduce to max value.
            if associated_x >= og_width: associated_x = og_width - 1
            if associated_y >= og_height: associated_y = og_height - 1
            
            # (Note: same thought as aforementioned "x-in-the-y")
            output_array[new_y, new_x] = shaped_image_array[associated_y, associated_x]
           
    output_array.astype('uint8').tofile(f'{name}_{new_width}x{new_height}_NearestNeighbour.raw') 
    return output_array


# Resample using a Weighted Average approach:
# Each new pixel will reside within the relative bounds of the four surrounding (original) pixel locations.
# Take a weighted average of the new pixel's distance to its surrounding neighbours and their intensity level. 
def weightedAverage(name, shaped_image_array, original_dimensions, new_dimensions ):
    og_width, og_height = original_dimensions
    new_width, new_height = new_dimensions  
    
    # Create an output array for the larger rose, fill with zeroes as safe default.
    output_array = np.zeros((new_height, new_width), dtype = np.uint8)
    
    # Calculate the dimensional ratios between the old and new photos 
    width_ratio =  og_width / new_width
    height_ratio = og_height / new_height
    
    # Map each of the pixels in the new map to the nearest pixel in the old image
    for new_y in range(new_height):
        for new_x in range(new_width):
            # Calculate the position of the associated pixel (from the original image) using the ratios and current loop iterators
            point_x = width_ratio * new_x
            point_y = height_ratio * new_y
            
            
            x0 = math.floor(point_x) # left pixel
            x1 = min(x0 + 1, og_width -1) # right
    
            y0 = math.floor(point_y) # top
            y1 = min(y0 + 1, og_height - 1) # bottom
            
            
            # Find the distance between the point and the relative origin
            dx = point_x - x0  
            dy = point_y - y0
            
            # Use 2D linear interpolation to calculate the weighted intensity values
            top_left_weighted = (1 - dx) * (1 - dy) * shaped_image_array[y0, x0]
            bottom_left_weighted =  dy * (1 - dx) * shaped_image_array[y0, x1]
            top_right_weighted = dx * (1 - dy) * shaped_image_array[y1, x0]
            bottom_left_weighted =  dy * dx * shaped_image_array[y1, x1]
            
            # sum the weighted values to get the value of the current new-image pixel
            weighted_average = top_left_weighted + bottom_left_weighted +  top_right_weighted + bottom_left_weighted
            
            # Note: x and y values are swapped here because y refers to the row, and x refers to the column ([height: rows] and [width: columns])
            output_array[new_y, new_x] = weighted_average
        
    output_array.astype('uint8').tofile(f'{name}_{new_width}x{new_height}_WeightedAverage.raw') 
    return output_array
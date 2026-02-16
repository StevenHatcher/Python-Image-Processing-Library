from PIL import Image
import numpy as np
import cv2 as cv

# Import image and convert it to 8-bit grayscale
img = Image.open("image.png")
img_grayscale = img.convert("L")

gamma_levels = [0.1, 0.5, 0.75, 1.0, 1.1, 1.2, 1.3, 1.5, 1.7, 2.0, 2.2, 2.4, 2.6]
c = 1 # positive constant

img_array = np.array(img_grayscale, dtype=np.uint8) / 255.0 # Convert image to numpy array to modify individual pixels, then normalize to work with power curve

for gamma in gamma_levels:
    # s = cr^y where c and y (gamma) are positive constants
    img_gamma_corrected_array = c * (img_array ** gamma) # Use given formula to correct the gamma in the normalized array
    img_gamma_corrected_array = (img_gamma_corrected_array * 255).astype(np.uint8) # Denormalize the intensity values

    img_gamma_corrected_image = Image.fromarray(img_gamma_corrected_array, mode="L")
    img_gamma_corrected_image.save("brain_scan_gamma_"+ str(gamma) + ".png")

# Import the image as a cv object equalize the histogram.
img_cv = cv.imread("img.png", cv.IMREAD_GRAYSCALE)
img_histogram_equalization = cv.equalizeHist(img_cv)
cv.imwrite("img_histogram_equalization.png", img_histogram_equalization)
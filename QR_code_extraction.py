from PIL import Image
import numpy as np
import cv2 as cv
import math

# Corrections needed in this file.


img = cv.imread(".png", cv.IMREAD_GRAYSCALE) # Import the  image as a grayscale cv object
qr_code_detector = cv.QRCodeDetector() # Create opencv QRCodeDetector object

retval, points = qr_code_detector.detect(img) # Use QRCodeDetector() object method detect() to get the locations of the QR code corners
print(points)
# [578.5369  404.7136 ] Top Left (p1)
# [721.34674 421.3194 ] Top Right (p3)
# [564.3142  544.75244] Bottom Left (p2)

# Translate: p1 needs to be moved to (0,0), so translate all points left by 578.5369, and up by 404.7136
translation_matrix = np.array([
    [1.0, 0.0, -points[0][0]],
    [0.0, 1.0, -points[0][1]],
    [0.0, 0.0, 1.0]
], dtype=np.float32)

# translated_img = cv.warpAffine(_img, translation_matrix, (816, 790))

# Rotate: Use differences between the x and y positions of p1 and p3 to calculate the opposite, adjacent, and hypotenuse lengths to use in calculating the rotation angle
# p1 to p3
adjacent = points[1][0] - points[0][0]
opposite = points[1][1] - points[0][1]
hypotenuse = math.sqrt(adjacent ** 2 + opposite ** 2)

cos = adjacent / hypotenuse
sin = opposite / hypotenuse  

rotation_matrix = np.array([
    [cos, sin, 0.0],
    [-sin, cos, 0.0],
    [0.0, 0.0, 1.0]
], dtype=np.float32)

 
# Scale: The calculated hypotenuse has been rotated to run along x=0 now, meaning p3's x value is 144. This needs to be scaled up to 256, which is a horizontal scaling factor of 256 / 144 = 1.7777777
# I have calculated the post-rotation length of p1->p2 to be ~141. This needs to be scaled up to 256, which is a vertical scaling factor of 256 / 141 = 1.8156
scaling_matrix = np.array([
    [(256/144), 0, 0],
    [0, (256/141), 0],
    [0, 0, 1]
], dtype=np.float32)

# scaled_img = cv.warpAffine(rotated_img, scaling_matrix, (256, 256))

transformation_matrix = scaling_matrix @ rotation_matrix @ translation_matrix
finalized_img = cv.warpPerspective(img, transformation_matrix, (256, 256))

cv.imwrite("Cropped_QR_Code2.png", finalized_img)



img = Image.open("Cropped_QR_Code2.png") # 1-bit pixels, black and white
img = img.convert("L") # 160000 bytes (8-bits per pixel)
img = img.convert("1") # 160000 bytes (8-bits per pixel)

img.save("Cropped_QR_Code_1bit2.png")

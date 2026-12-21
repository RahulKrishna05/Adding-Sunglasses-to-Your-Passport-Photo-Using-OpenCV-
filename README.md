# Adding-Sunglasses-to-Your-Passport-Photo-Using-OpenCV-
## Workshop -1 Adding Sunglasses to Your Passport Photo Using OpenCV
## Name: Rahul Krishna S
## Reg_No: 212223040162
# Import libraries
import cv2
import numpy as np
import matplotlib.pyplot as plt
# Load the Face Image
faceImage = cv2.imread('R.JPG')
plt.imshow(faceImage[:,:,::-1]);plt.title("Face")

<img width="476" height="434" alt="43e10601-39eb-4992-8e0b-08702dead2e7" src="https://github.com/user-attachments/assets/ad70aab8-cc9a-4d5c-b506-8a0975a12e7f" />

faceImage.shape
#resized_faceImage.shape
faceImage.shape
# Load the Sunglass image with Alpha channel
# (http://pluspng.com/sunglass-png-1104.html)
glassPNG = cv2.imread('sunglass.png',-1)
plt.imshow(glassPNG[:,:,::-1]);plt.title("glassPNG")

<img width="552" height="280" alt="772d196a-1f17-4ab5-914d-0ea23e2ceaad" src="https://github.com/user-attachments/assets/b37effad-bd65-417d-8b53-6e0479615326" />

# Resize the image to fit over the eye region
glassPNG = cv2.resize(glassPNG, (540, 170))
print("image Dimension ={}".format(glassPNG.shape))
# Separate the Color and alpha channels
glassBGR = glassPNG[:,:,0:3]
glassMask1 = glassPNG[:,:,3]
# Display the images for clarity
plt.figure(figsize=[15,15])
plt.subplot(121);plt.imshow(glassBGR[:,:,::-1]);plt.title('Sunglass Color channels');
plt.subplot(122);plt.imshow(glassMask1,cmap='gray');plt.title('Sunglass Alpha channel');

<img width="1219" height="231" alt="c2548f4d-b345-4e38-901c-c91345a1d8db" src="https://github.com/user-attachments/assets/b5fb84ec-2fec-439e-84c9-70839b90504e" />

# Make a copy
#faceWithGlassesNaive = resized_faceImage.copy()
faceWithGlassesNaive = faceImage.copy()

# Replace the eye region with the sunglass image
faceWithGlassesNaive[420:590, 390:930]=glassBGR

plt.imshow(faceWithGlassesNaive[...,::-1])

<img width="476" height="418" alt="1839f355-ee97-4db2-b0a1-356bd43781e2" src="https://github.com/user-attachments/assets/fd705adc-33cf-4303-bc65-933909f7b6d4" />

# Make the dimensions of the mask same as the input image.
# Since Face Image is a 3-channel image, we create a 3 channel image for the mask
glassMask = cv2.merge((glassMask1,glassMask1,glassMask1))

# Make the values [0,1] since we are using arithmetic operations
glassMask = np.uint8(glassMask/255)

# Make a copy
faceWithGlassesArithmetic = faceImage.copy()

# Get the eye region from the face image
eyeROI= faceWithGlassesArithmetic[420:590, 390:930]

# Use the mask to create the masked eye region
maskedEye = cv2.multiply(eyeROI,(1-  glassMask ))

# Use the mask to create the masked sunglass region
maskedGlass = cv2.multiply(glassBGR,glassMask)

# Combine the Sunglass in the Eye Region to get the augmented image
eyeRoiFinal = cv2.add(maskedEye, maskedGlass)

# Display the intermediate results
plt.figure(figsize=[20,20])
plt.subplot(131);plt.imshow(maskedEye[...,::-1]);plt.title("Masked Eye Region")
plt.subplot(132);plt.imshow(maskedGlass[...,::-1]);plt.title("Masked Sunglass Region")
plt.subplot(133);plt.imshow(eyeRoiFinal[...,::-1]);plt.title("Augmented Eye and Sunglass")

<img width="1606" height="208" alt="e01c3cef-e0d4-455c-a3c3-2c26a4d53aa5" src="https://github.com/user-attachments/assets/93a83e63-7aa5-4c79-924e-73e20eebfd9c" />

# Replace the eye ROI with the output from the previous section
faceWithGlassesArithmetic[420:590, 390:930]=eyeRoiFinal

# Display the final result
plt.figure(figsize=[20,20]);
plt.subplot(121);plt.imshow(faceImage[:,:,::-1]); plt.title("Original Image");
plt.subplot(122);plt.imshow(faceWithGlassesArithmetic[:,:,::-1]);plt.title("With Sunglasses");

<img width="1615" height="698" alt="d1623da4-d95d-4703-8300-c96fd5d76ef4" src="https://github.com/user-attachments/assets/9b27cc2f-45c9-4a04-9bd4-a1e820e1cfde" />


from tensorflow.keras.models import load_model
#keras lin is used for the build and train model easity
from time import sleep
#this is used for the pause the program
from keras.preprocessing.image import img_to_array
#this is used for the convert the image into the arrays which is the deeplearning models uses
from keras.preprocessing import image
#used to convert the image into the arrays
import cv2
#open source computer vision library which is used for the imags and the video
import numpy as np
#we know because we do the arrays operation in with the image so that we use this




face_classifer = cv2.CascadeClassifier('./haarcascade_frontface_default.xml')
#used for detect the image or the video this is the pretarined xml file or we can call it as
#inbuilt model
classifier = load_model('./Emotion_Dectection.h5')
#this is the also a model which it is the pretrained for the emotion

class_labels=['Anger', 'Happyy', 'Neutral', 'Sad', 'Suprise']
#based on the facial expressio label will be displayed on the screen

cap = cv2.VideoCapture(0)

#Used to start the webcab

while True:#runs continue infinite time
    # Grab a single frame of video
    ret, frame = cap.read()#captures the frame in the video
    labels = []
    gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)#convert the image in to the black and the white
    faces = face_classifier.detectMultiScale(gray,1.3,5)#detect the face

    for (x,y,w,h) in faces:#loop throiugh the each face
        cv2.rectangle(frame,(x,y),(x+w,y+h),(255,0,0),2)#draw the rectange arounf the face to recognize
        roi_gray = gray[y:y+h,x:x+w]#crop the face base on the face shape and the size
        roi_gray = cv2.resize(roi_gray,(48,48),interpolation=cv2.INTER_AREA)
        #Reshap the face based on the face size


        if np.sum([roi_gray])!=0:
            roi = roi_gray.astype('float')/255.0#converts the face based onthe array
            roi = img_to_array(roi)
            roi = np.expand_dims(roi,axis=0)

        # make a prediction on the ROI, then lookup the class

            preds = classifier.predict(roi)[0]#predicts the emption
            print("\nprediction = ",preds)
            label=class_labels[preds.argmax()]
            print("\nprediction max = ",preds.argmax())
            print("\nlabel = ",label)
            label_position = (x,y)
            cv2.putText(frame,label,label_position,cv2.FONT_HERSHEY_SIMPLEX,2,(0,255,0),3)
        else:#No face prints this 
            cv2.putText(frame,'No Face Found',(20,60),cv2.FONT_HERSHEY_SIMPLEX,2,(0,255,0),3)
        print("\n\n")
    cv2.imshow('Emotion Detector',frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

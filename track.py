#helps us with numerical computing such as high level mathematical functions and large arrays
import numpy as np
#parse
import argparse
#OpenCV library used for computer vision and detection
import cv2

#initilization of the current frame of the video
frame = None
#used to update the list of points for our ROI(Region of Interest)
roiPts = []
#used to tell us if we are currently slecting the object to track or not
inputMode = False

def selectROI(event, x, y, flags, param):
    #grab the reference to the current frame, list of ROI
    
    
    #global variables are accessible from anywhere within the Python file
    global frame, roiPts, inputMode

    #if we are in ROI selection mode, mouse was clicked and we dont have our four points yet
    #so we update the list of ROI points with the (x,y) location of the click and draw the circle
    
    #cv2.EVENT_LBUTTONDOWN indicates mouse button was clicked
    if inputMode and event == cv2.EVENT_LBUTTONDOWN and len(roiPts) < 4:
        roiPts.append((x,y))
        cv2.circle(frame,(x,y),4,(0,255,0),2)
        cv2.imshow("frame",frame)

def main():

    print("Starting main function...")

    #parse the arguments
    ap = argparse.ArgumentParser()
    ap.add_argument("-v","--video",
                    help = "path to the (optional) video file")
    args = vars(ap.parse_args())


    #grabs reference to the current frame, list of ROI
    #points and whether or not we are in input mode
    global frame, roiPts, inputMode

    #if there sno video file to open, switch over to grabbing live frames form the camera
    if not args.get("video",False):
        camera = cv2.VideoCapture(0)
    #open the file for reading frames
    else:
        camera = cv2.VideoCapture(args["video"])

    #setup mouse callback for our prgram to respon to mouse interactions 
    cv2.namedWindow("frame")
    cv2.setMouseCallback("frame", selectROI)

    #TERM_CRITERIA_EPS is a flag used within TermCriteria to terminate an iterative algorithm
    #we initialize this when a maximum of ten iterations or movements by at least one pixel
    #along with the bounding box of the ROI have happened
    termination = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,10,1)
    roiBox = None

    #this while loop will keep looping over the frames
    while True:
        #grab the current frame
        (grabbed,frame) = camera.read()
        print(grabbed)
        #check if we reached end of video
        if not grabbed:
            print("No frame grabbed")
            break
        

        if roiBox is not None:

            #convert the current frame to the HSV color space

            #HSV color space in OpenCV is a cylindrical representation of color points used for object tracking
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            #.calcBackProject is used to calculate back projection of a histogram
            #histograms are used to find the shape, center and spread of a dataset
            backProj = cv2.calcBackProject([hsv],[0],roiHist,[0,180],1)

            #apply cam shift to the back projection, convert the
            #points to a bounding box, and then draw them
            #CamShift is the main method that tracks objects in video
            (r,roiBox) = cv2.CamShift(backProj, roiBox, termination)
            # pts = np.int0(cv2.cv.BoxPoints(r))
            pts = cv2.boxPoints(r).astype(int)
            cv2.polylines(frame,[pts],True,(0,255,0),2)

        #show the frame and record if the user presses a key
        cv2.imshow("frame",frame)
        print("Displaying frame...")

        #.waitKey reads keyboard keys
        key = cv2.waitKey(1) & 0xFF

        #handle if the 'i' key is pressed then go into ROI selection mode
        if key == ord("i") and len(roiPts) < 4:
            #indicate that we are in input mode and lcone the frame
            inputMode = True
            orig = frame.copy()

            #keep looping until we get all 4 ROI points | freezes video frame
            #once ROI points selected pressing any key will exit ROI selection mode
            while len(roiPts) < 4:
                cv2.imshow("frame",frame)
                cv2.waitKey(0)

            #determine the top left(tl) and bottom right(br) oiubts
            roiPts = np.array(roiPts)
            s = roiPts.sum(axis = 1)
            tl = roiPts[np.argmin(s)]
            br = roiPts[np.argmax(s)]


            #convert ROI from bounding box to the HSV color space
            roi = orig[tl[1]:br[1], tl[0]:br[0]]
            roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            #roi = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)


            #compute a HSV histogram for the ROI and store the bounding box
            roiHist = cv2.calcHist([roi],[0],None,[16],[0,180])
            roiHist = cv2.normalize(roiHist,0,255,cv2.NORM_MINMAX)
            roiBox = (tl[0],tl[1],br[0],br[1])

        #pressing q stops the loop
        elif key == ord("q"):
            break

    #cleanup the camera and close open windows
    camera.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
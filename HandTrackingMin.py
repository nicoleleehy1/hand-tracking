import cv2
import mediapipe as mp
import time

cap = cv2.VideoCapture(0)

mpHands = mp.solutions.hands
hands = mpHands.Hands()
mpDraw = mp.solutions.drawing_utils

# Bigger dot and thicker line settings
dot_style = mpDraw.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=5)
line_style = mpDraw.DrawingSpec(color=(255, 0, 0), thickness=2)

prevTime = 0
currTime = 0

while True:
    success, img = cap.read()
    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(imgRGB)

    if results.multi_hand_landmarks:
        for handLandmark in results.multi_hand_landmarks:
            for id, lm in enumerate(handLandmark.landmark):
                print(id,lm)
                h, w, c= img.shape
                cx, cy = int(lm.x * w), int(lm.y * h) #get pixel value
                print(id, cx, cy)

                if id == 4:
                    cv2.circle(img, (int(cx), int(cy)), 15, (255, 0, 0), cv2.FILLED)


            mpDraw.draw_landmarks(
                img,
                handLandmark,
                mpHands.HAND_CONNECTIONS,
                dot_style,
                line_style
            )

    currTime = time.time()
    fps = 1/(currTime-prevTime)
    prevTime = currTime

    cv2.putText(img, str(int(fps)), (10,70), cv2.FONT_HERSHEY_PLAIN, 3, (255,0,255), 3)

    cv2.imshow("Image", img)
    cv2.waitKey(1)

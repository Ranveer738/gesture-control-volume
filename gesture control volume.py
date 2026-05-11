import cv2
import mediapipe as mp
import numpy as np
from pycaw.pycaw import AudioUtilities,IAudioEndpointVolume
import screen_brightness_control as sbc

mp_hands=mp.solutions.hands
hands=mp_hands.Hands()
draw=mp.solutions.drawing_utils

dev=AudioUtilities.GetSpeakers()
vol=dev.EndpointVolume.QueryInterface(IAudioEndpointVolume)
minv,maxv=vol.GetVolumeRange()[:2]

cap=cv2.VideoCapture(0)

while True:
    ok,img=cap.read()
    if not ok: break

    img=cv2.flip(img,1)
    h,w,ok=img.shape
    rgb=cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
    res=hands.process(rgb)

    if res.multi_hand_landmarks and res.multi_handedness:
        for i,hand in enumerate(res.multi_hand_landmarks):
            label=res.multi_handedness[i].classification[0].label
            lm=hand.landmark
            p1,q1=int(lm[4].x*w),int(lm[4].y*h)
            p2,q2=int(lm[8].x*w),int(lm[8].y*h)
            dist=np.hypot(p2-p1,q2-q1)
            draw.draw_landmarks(img,hand,mp_hands.HAND_CONNECTIONS)
            cv2.line(img,(p1,q1),(p2,q2),(0,255,0),3)
            if label=="Left":
                v=np.interp(dist,[30,200],[minv,maxv])
                vol.SetMasterVolumeLevel(v,None)
            else:
                bri=int(np.interp(dist,[30,200],[0,100]))
                sbc.set_brightness(bri)
    cv2.imshow("Gesture Control",img)
    if cv2.waitKey(1) & 0xFF==ord('q'):break
cap.release()
cv2.destroyAllWindows()

        
    

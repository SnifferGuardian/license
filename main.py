import cv2
import os
import subprocess
from ultralytics import YOLO

cap = cv2.VideoCapture(0) 

model = YOLO("HurricaneOD_beta.pt", task='detect')



print("Starting stream... Press 'q' to quit.")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break
    results = model(frame, stream=True, conf=0.5)

    for r in results:
        for box in r.boxes:
            # Get coordinates
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            
            # 3. Crop and Save
            # We add a small buffer so the OCR in 'stuff.py' has room to breathe
            plate_crop = frame[y1:y2, x1:x2]
            
            if plate_crop.size > 0:
                img_name = os.path.join("licenseplate.jpg")
                cv2.imwrite(img_name, plate_crop)
                
                print(f"Plate captured! Saved to {img_name}")

                # 4. Run your external script
                # We pass the image path as an argument to stuff.py
                try:
                    subprocess.run(["python", "stuff.py", img_name], check=True)
                except Exception as e:
                    print(f"Error running stuff.py: {e}")

            # Draw a box on the live preview so you know it's working
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # Show the live feed
    cv2.imshow("Real-time License Plate Detection", frame)

    # Press 'q' to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
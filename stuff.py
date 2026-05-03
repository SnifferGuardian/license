import cv2
import easyocr
from ultralytics import YOLO

reader = easyocr.Reader(['th', 'en'], gpu=True)

model = YOLO("HurricaneOD_beta.pt", task='detect')

def run_ocr():
    img = cv2.imread("licenseplate.jpg")
    if img is None:
        print("Error: Image not found.")
        return
    
    results = model(img)
    
    for r in results:
        for box in r.boxes.xyxy:
            x1, y1, x2, y2 = map(int, box)
            
            # Crop the plate
            plate_crop = img[y1:y2, x1:x2]
            
            # Run OCR
            result = reader.readtext(plate_crop, detail=0, paragraph=True)
            
            if result:
                plate_text = result[0]
                print(f"Detected Plate: {plate_text}")
                
                # --- FIX: Added encoding="utf-8" ---
                with open("detected_plates.txt", "a", encoding="utf-8") as f:
                    f.write(plate_text + "\n")
                


if __name__ == "__main__":
    run_ocr()
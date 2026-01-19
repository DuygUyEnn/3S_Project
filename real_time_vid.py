CAN_CACHE = {}
import cv2
import os
from ultralytics import YOLO

import psycopg2

import torch
import clip
from PIL import Image
import numpy as np

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")
clip_model, preprocess = clip.load("ViT-B/32", device=device)



conn_pg = psycopg2.connect(
    host="localhost",
    port="can_not_reveal XD",
    database="db_3s",
    user="postgres",
    password="can_not_reveal XD"
)
cursor = conn_pg.cursor()

## Load reference images
def load_reference_embeddings():
    cursor.execute("""
        SELECT barcode, local_picture_path
        FROM can_references
    """)
    rows = cursor.fetchall()

    ref_data = []  # [(barcode, embedding)]

    for barcode, local_path in rows:

        if not os.path.exists(local_path):
            print(f"Reference image not found: {local_path}")
            continue
        
        img = Image.open(local_path).convert("RGB")
        img_input = preprocess(img).unsqueeze(0).to(device)

        with torch.no_grad():
            emb = clip_model.encode_image(img_input)
            emb /= emb.norm(dim=-1, keepdim=True)

        ref_data.append((barcode, emb.cpu()))

    return ref_data

REFERENCE_EMBS = load_reference_embeddings()


## Clip identification
def identify_can_by_clip(crop_bgr, threshold = 0.75):
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(crop_rgb)

    img_input = preprocess(pil_img).unsqueeze(0).to(device)

    with torch.no_grad():
        emb = clip_model.encode_image(img_input)
        emb /= emb.norm(dim=-1, keepdim=True)

    best_score = -1
    best_barcode = None

    for barcode, ref_emb in REFERENCE_EMBS:
        score = torch.cosine_similarity(emb.cpu(), ref_emb).item()
        if score > best_score:
            best_score = score
            best_barcode = barcode

    if best_score < threshold:
        return None, best_score

    return best_barcode, best_score

## Database check
def check_can_in_database(barcode):

    if barcode in CAN_CACHE:
        return CAN_CACHE[barcode]

    cursor.execute("""
        SELECT product_name, material, can_state
        FROM can_information
        WHERE barcode = %s
        LIMIT 1
    """, (barcode,))

    row = cursor.fetchone()

    if row is None:
        result = ("unknown", "Unknown can", "REJECT")
    else:
        product_name, material, can_state = row
        result = (product_name, material, can_state)

    CAN_CACHE[barcode] = result
    return result

def reset_cache(): # reset cache when new record inserted to database
    global CAN_CACHE
    CAN_CACHE = {}  



# model = YOLO("yolov8n.pt")
detection_model = YOLO("C:\\Users\\duynguyen\\runs\\detect\\train7\\weights\\best.pt") 
# clasification_model = YOLO("C:\\Users\\duynguyen\\runs\\classify\\train5\\weights\\best.pt")  

## camera setup
cap = cv2.VideoCapture(1) # Use 0 for webcam or provide video file path
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
cap.set(cv2.CAP_PROP_FPS, 30)

if not cap.isOpened(): # Check if camera opened successfully
    print("Error: Could not open video.")
    exit()

window_name = "Real-Time Detection + Classification"
cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
cv2.resizeWindow(window_name, 1920, 1080)



while True:
    ret, frame = cap.read() # read a frame from the camera
    if not ret: # if can not read frame, break the loop
        print("Error: Could not read frame.")
        break

    
    result = detection_model(frame) # run detection model on the frame

    #Draw bounding boxes and labels on the frame
    for r in result:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0]) # Bounding box coordinates
            detect_conf = box.conf[0] # Confidence score
            

            if detect_conf > 0.6: # Confidence threshold **************************************************************************
                
                # crop can
                crop = frame[y1:y2, x1:x2]
                if crop.size == 0:
                    continue

                barcode, sim_score = identify_can_by_clip(crop)
              

                print(f"CLIP score: {sim_score:.3f} | result: {barcode}") 
                if barcode is None:
                    color = (255, 0, 0)
                    label = f"UNKNOWN CAN | REJECT | sim_conf: {sim_score:.2f} | detect_conf: {detect_conf:.2f}"
                else:
                    name, material, status = check_can_in_database(barcode)
                    color = (0, 255, 0) if status == "good" else (0, 0, 255)
                    label = f"Name: {name} | {material} | {status} | sim_conf: {sim_score:.2f}"


                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
                cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

                
    

    cv2.imshow(window_name, frame)


    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()


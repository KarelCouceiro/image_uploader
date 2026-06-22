from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import Response
import io
import cv2
import numpy as np
from PIL import Image

app = FastAPI(title="Smart Dynamic Wall Fitting API")

@app.post("/api/process-images")
async def process_images(file1: UploadFile = File(...), file2: UploadFile = File(...)):
    try:
        # 1. Load Files into PIL and OpenCV
        room_bytes = await file1.read()
        picture_bytes = await file2.read()
        
        room_pil = Image.open(io.BytesIO(room_bytes)).convert("RGB")
        picture_pil = Image.open(io.BytesIO(picture_bytes)).convert("RGB")
        room_w, room_h = room_pil.size
        pic_w, pic_h = picture_pil.size
        pic_aspect = pic_w / pic_h
        
        # Convert room to OpenCV grayscale matrix
        nparr = np.frombuffer(room_bytes, np.uint8)
        img_cv = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
        
        # 2. Edge Detection & Negative Masking
        edges = cv2.Canny(gray, 50, 150)
        # Dilate edges so the painting maintains a safe buffer from furniture/ceilings
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
        dilated_edges = cv2.dilate(edges, kernel, iterations=1)
        empty_space_mask = cv2.bitwise_not(dilated_edges)
        
        # 3. Find Largest Connected Component (Empty Wall Detection)
        # Find all distinct clean white regions
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(empty_space_mask)
        
        # Filter out background/border components and find the largest one
        # stats matrix format: [left, top, width, height, total_area]
        largest_wall_idx = -1
        max_area = -1
        
        # Restrict wall search bounds to avoid edge-of-photo noise (skirting boards, outer edges)
        margin_x = int(room_w * 0.05)
        margin_y = int(room_h * 0.05)
        
        for i in range(1, num_labels): # Start at 1 to skip the black edge mask background
            x, y, w, h, area = stats[i]
            
            # Ensure the wall region isn't tiny and sits roughly within viewable bounds
            if (x > margin_x and (x + w) < (room_w - margin_x) and 
                y > margin_y and (y + h) < (room_h - margin_y)):
                if area > max_area:
                    max_area = area
                    largest_wall_idx = i

        # Fallback if no ideal large component is isolated
        if largest_wall_idx == -1:
            # Revert to standard safe center box coordinates
            wall_x, wall_y = int(room_w * 0.25), int(room_h * 0.25)
            wall_w, wall_h = int(room_w * 0.50), int(room_h * 0.40)
        else:
            wall_x, wall_y, wall_w, wall_h = stats[largest_wall_idx]

        # 4. Refit Picture Inside Detected Wall Bounds (Keeping Proportions)
        wall_aspect = wall_w / wall_h
        
        if pic_aspect > wall_aspect:
            # Picture is wider than the empty wall space aspect ratio
            fit_w = int(wall_w * 0.85) # Keep a 15% padding margin inside the wall block
            fit_h = int(fit_w / pic_aspect)
        else:
            # Picture is taller than the empty wall space aspect ratio
            fit_h = int(wall_h * 0.85)
            fit_w = int(fit_h * pic_aspect)
            
        resized_picture = picture_pil.resize((fit_w, fit_h), Image.Resampling.LANCZOS)
        
        # 5. Calculate Center Position relative ONLY to that wall segment
        wall_center_x = wall_x + (wall_w // 2)
        wall_center_y = wall_y + (wall_h // 2)
        
        paste_x = wall_center_x - (fit_w // 2)
        paste_y = wall_center_y - (fit_h // 2)
        
        # 6. Composite onto Room Layout
        output_image = room_pil.copy()
        output_image.paste(resized_picture, (paste_x, paste_y))
        
        # 7. Deliver binary payload back to WordPress PHP
        output_buffer = io.BytesIO()
        output_image.save(output_buffer, format="JPEG", quality=90)
        return Response(content=output_buffer.getvalue(), media_type="image/jpeg")

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Dynamic refitting failed: {str(e)}")
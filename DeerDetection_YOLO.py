from ultralytics import YOLO
import csv
from pathlib import Path

# Get directory from user
print("="*60)
print("DEER DETECTION SCRIPT - YOLOv8 AI Version")
print("="*60)
image_dir = input("\nEnter the path to your game camera images: ").strip()

# Remove quotes if user copied path with quotes
image_dir = image_dir.strip('"').strip("'")

# Set output CSV to same directory as images
output_csv = str(Path(image_dir) / 'deer_detections_yolo.csv')

# Configuration
image_extensions = ['*.jpg', '*.jpeg', '*.JPG', '*.JPEG', '*.png', '*.PNG']

print(f"\nLooking in: {image_dir}")
print(f"Results will be saved to: {output_csv}")

# Check if directory exists
if not Path(image_dir).exists():
    print(f"\n❌ ERROR: Directory not found: {image_dir}")
    print("Please check the path and try again.")
    exit()

# Count total images first
total_images = sum(1 for ext in image_extensions for _ in Path(image_dir).glob(ext))

if total_images == 0:
    print(f"\n❌ ERROR: No images found in {image_dir}")
    exit()

print(f"Found {total_images} images to process")

# Ask user if they want to proceed
proceed = input(f"\nProceed with AI analysis? (y/n): ").strip().lower()
if proceed != 'y':
    print("Analysis cancelled.")
    exit()

print("\nLoading YOLOv8 model (this may take a moment on first run)...")

# Load pre-trained YOLOv8 model
# The model will auto-download on first run (~6MB)
model = YOLO('yolov8n.pt')  # 'n' = nano (fastest), can use 's', 'm', 'l', 'x' for more accuracy

print("Model loaded! Starting analysis...\n")

# Confidence threshold - adjust if needed (0.0 to 1.0)
CONFIDENCE_THRESHOLD = 0.25  # Lower = more detections, higher = fewer false positives

results_list = []
processed = 0
flagged = 0

# Get all image files
all_images = []
for ext in image_extensions:
    all_images.extend(Path(image_dir).glob(ext))

# Process images
for image_file in all_images:
    processed += 1
    
    # Run YOLO detection
    results = model(str(image_file), verbose=False)
    
    # Check for animals in the image
    deer_count = 0
    max_confidence = 0
    detected_animals = []
    
    for result in results:
        for box in result.boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            class_name = result.names[class_id]
            
            # COCO dataset classes that might be deer or similar animals:
            # 16 = bird, 17 = cat, 18 = dog, 19 = horse, 20 = sheep
            # 21 = cow, 22 = elephant, 23 = bear, 24 = zebra, 25 = giraffe
            
            # Focus on animals that could be deer (or are deer-like)
            # In COCO, there's no specific "deer" class, but they often get detected as:
            # - horse (19), cow (21), sheep (20), or dog (18)
            animal_classes = [16, 17, 18, 19, 20, 21, 22, 23, 24, 25]
            
            if class_id in animal_classes and confidence >= CONFIDENCE_THRESHOLD:
                deer_count += 1
                max_confidence = max(max_confidence, confidence)
                detected_animals.append(f"{class_name}({confidence:.2f})")
    
    # If any animals detected, flag the image
    if deer_count > 0:
        flagged += 1
        results_list.append({
            'filename': image_file.name,
            'animal_count': deer_count,
            'max_confidence': round(max_confidence, 3),
            'detected_as': ', '.join(detected_animals),
            'camera_location': ''
        })
        print(f"✓ Flagged: {image_file.name} - {', '.join(detected_animals)}")
    
    # Progress indicator
    if processed % 50 == 0:
        print(f"Processed {processed}/{total_images} images, flagged {flagged}...")

# Write results to CSV
with open(output_csv, 'w', newline='') as csvfile:
    writer = csv.DictWriter(csvfile, fieldnames=['filename', 'animal_count', 'max_confidence', 'detected_as', 'camera_location'])
    writer.writeheader()
    writer.writerows(results_list)

print(f"\n{'='*60}")
print(f"AI Analysis Complete!")
print(f"Total images processed: {processed}")
print(f"Images flagged: {flagged} ({round(flagged/processed*100, 1) if processed > 0 else 0}%)")
print(f"Results saved to: {output_csv}")
print(f"{'='*60}")

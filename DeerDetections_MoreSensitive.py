from ultralytics import YOLO
import csv
import subprocess
import sys
from pathlib import Path

# Get directory from user first
print("="*60)
print("DEER DETECTION SCRIPT - YOLOv8 AI Version")
print("="*60)
image_dir = input("\nEnter the path to your game camera images: ").strip()

# Remove quotes if user copied path with quotes
image_dir = image_dir.strip('"').strip("'")

# Ask user for sensitivity level
print("\n" + "="*60)
print("SENSITIVITY SETTINGS")
print("="*60)
print("Higher numbers = More conservative (fewer false positives, might miss some deer)")
print("Lower numbers = More sensitive (catches more deer, more false positives)")
print("\nRecommended range: 0.10 to 0.30")
print("  0.10 = Very sensitive (catches almost everything)")
print("  0.175 = Balanced (good middle ground)")
print("  0.25 = Conservative (fewer false positives)")
print("="*60)

while True:
    try:
        sensitivity = input("\nEnter confidence threshold (0.10 to 0.30): ").strip()
        CONFIDENCE_THRESHOLD = float(sensitivity)
        if 0.05 <= CONFIDENCE_THRESHOLD <= 0.50:
            break
        else:
            print("Please enter a number between 0.05 and 0.50")
    except ValueError:
        print("Please enter a valid number (e.g., 0.175)")

print(f"\nUsing confidence threshold: {CONFIDENCE_THRESHOLD}")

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
model = YOLO('yolov8n.pt')

print(f"Model loaded! Starting analysis with confidence threshold: {CONFIDENCE_THRESHOLD}...\n")

results_list = []
processed = 0
flagged = 0

# Get all image files
all_images = []
for ext in image_extensions:
    all_images.extend(Path(image_dir).glob(ext))

# Process images with user-selected sensitivity
for image_file in all_images:
    processed += 1
    
    # Run YOLO detection with user-selected confidence threshold
    results = model(
        str(image_file), 
        conf=CONFIDENCE_THRESHOLD,
        iou=0.4,
        verbose=False
    )
    
    # Check for animals in the image
    deer_count = 0
    max_confidence = 0
    detected_animals = []
    
    for result in results:
        for box in result.boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            class_name = result.names[class_id]
            
            # Animal classes - deer often detected as these
            animal_classes = [16, 17, 18, 19, 20, 21, 22, 23, 24, 25]
            
            if class_id in animal_classes:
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
            'full_path': str(image_file),
            'camera_location': ''
        })
        print(f"✓ Flagged: {image_file.name} - {', '.join(detected_animals)}")
    
    # Progress indicator
    if processed % 50 == 0:
        print(f"Processed {processed}/{total_images} images, flagged {flagged}...")

# Write results to CSV
with open(output_csv, 'w', newline='') as csvfile:
    writer = csv.DictWriter(csvfile, fieldnames=['filename', 'animal_count', 'max_confidence', 'detected_as', 'full_path', 'camera_location'])
    writer.writeheader()
    writer.writerows(results_list)

print(f"\n{'='*60}")
print(f"AI Analysis Complete!")
print(f"Total images processed: {processed}")
print(f"Images flagged: {flagged} ({round(flagged/processed*100, 1) if processed > 0 else 0}%)")
print(f"Results saved to: {output_csv}")
print(f"\nConfidence threshold used: {CONFIDENCE_THRESHOLD}")
print(f"{'='*60}")

# Ask if user wants to move files
move_files = input("\nWould you like to move flagged images to OnlyDeer folder? (y/n): ").strip().lower()

if move_files == 'y':
    # Check if move_to_onlydeer.py exists
    move_script = Path('move_to_onlydeer.py')
    
    if move_script.exists():
        print("\nCalling move_to_onlydeer.py...")
        try:
            # Call the move script using subprocess
            result = subprocess.run([sys.executable, str(move_script)], check=True)
            print("\nFile moving complete!")
        except subprocess.CalledProcessError as e:
            print(f"\n⚠ Error running move script: {e}")
        except Exception as e:
            print(f"\n⚠ Unexpected error: {e}")
    else:
        print(f"\n❌ ERROR: move_to_onlydeer.py not found in current directory")
        print("Please make sure move_to_onlydeer.py is in the same folder as this script.")
else:
    print("\nFiles remain in original location.")

print("\nAll done!")
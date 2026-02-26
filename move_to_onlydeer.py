import shutil
from pathlib import Path

print("="*60)
print("MOVE FILES TO OnlyDeer SUBFOLDER")
print("="*60)

# Get source directory from user first
source_dir = input("\nEnter the path to the folder with images: ").strip()
source_dir = source_dir.strip('"').strip("'")

# Check if directory exists
if not Path(source_dir).exists():
    print(f"\n❌ ERROR: Directory not found: {source_dir}")
    exit()

# Create OnlyDeer subfolder
only_deer_folder = Path(source_dir) / 'OnlyDeer'
only_deer_folder.mkdir(exist_ok=True)

print(f"\nSource folder: {source_dir}")
print(f"Destination folder: {only_deer_folder}")

# Image extensions to move
image_extensions = ['*.jpg', '*.jpeg', '*.JPG', '*.JPEG', '*.png', '*.PNG']

# Count files first
all_files = []
for ext in image_extensions:
    # Only get files in the main directory, not in subfolders
    all_files.extend([f for f in Path(source_dir).glob(ext) if f.parent == Path(source_dir)])

if len(all_files) == 0:
    print(f"\n❌ No image files found in {source_dir}")
    exit()

print(f"\nFound {len(all_files)} image files to move")

# Ask for confirmation
proceed = input(f"\nMove all {len(all_files)} images to OnlyDeer subfolder? (y/n): ").strip().lower()
if proceed != 'y':
    print("Operation cancelled.")
    exit()

print("\nMoving files...\n")

moved = 0
errors = 0

# Move each file
for image_file in all_files:
    try:
        destination = only_deer_folder / image_file.name
        shutil.move(str(image_file), str(destination))
        moved += 1
        print(f"✓ Moved: {image_file.name}")
    except Exception as e:
        errors += 1
        print(f"✗ Error moving {image_file.name}: {e}")

print(f"\n{'='*60}")
print(f"Move Complete!")
print(f"Files moved: {moved}")
if errors > 0:
    print(f"Errors: {errors}")
print(f"Destination: {only_deer_folder}")
print(f"{'='*60}")

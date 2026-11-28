import os
import csv
import re
import config

def build_manifest(output_dir=config.OUTPUT_DIR, csv_path="train.csv"):
    """Scans the output directory and generates a CSV manifest with true relative paths."""
    data = []
    
    if not os.path.exists(output_dir):
        print(f"Error: Output directory '{output_dir}' does not exist.")
        return

    files = os.listdir(output_dir)
    print(f"Scanning {len(files)} files in {output_dir}...")
    
    for filename in files:
        if not filename.endswith(".png"):
            continue
        
        match = re.match(r"^(.*)_(\d{5})_(.+\.png)$", filename)
        if match:
            raw_label = match.group(1)
            label = raw_label.replace("_", " ")
            
            # Force path to be strictly relative to the current working directory
            full_path = os.path.join(output_dir, filename)
            rel_filepath = os.path.relpath(full_path).replace("\\", "/")
            
            data.append({
                "filepath": rel_filepath,
                "filename": filename,
                "label": label
            })
            
    # Write to CSV
    with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["filepath", "filename", "label"])
        writer.writeheader()
        writer.writerows(data)
        
    print(f"Manifest successfully saved to {csv_path} with relative paths (e.g., output/filename.png).")

if __name__ == "__main__":
    build_manifest()
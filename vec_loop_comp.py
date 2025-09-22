from tile_matching_test import ProductionMosaicCreator
import time
import cv2

# Load your creator
creator = ProductionMosaicCreator()
creator.load_tile_dataset_from_file("nature.pkl")

# Test image
image_path = "test/animal.jpg"

# Compare both methods
print("Comparing tile matching methods...")

# Method 1: Your current vectorized approach
start_time = time.time()
mosaic_vectorized, info_vec = creator.create_mosaic(image_path, grid_cells=32)
vectorized_time = time.time() - start_time

# Method 2: Loop-based approach
start_time = time.time()
mosaic_loop, info_loop = creator.create_mosaic_loop_based(image_path, grid_cells=32)
loop_time = time.time() - start_time

# Compare results
print(f"\nPerformance Comparison:")
print(f"Vectorized method: {vectorized_time:.2f}s ({info_vec['cells_per_second']:.1f} cells/sec)")
print(f"Loop-based method: {loop_time:.2f}s ({info_loop['cells_per_second']:.1f} cells/sec)")
print(f"Speedup: {loop_time / vectorized_time:.1f}x faster with vectorized")

# Save both for visual comparison
cv2.imwrite("mosaic_vectorized.jpg", cv2.cvtColor(mosaic_vectorized, cv2.COLOR_RGB2BGR))
cv2.imwrite("mosaic_loop_based.jpg", cv2.cvtColor(mosaic_loop, cv2.COLOR_RGB2BGR))
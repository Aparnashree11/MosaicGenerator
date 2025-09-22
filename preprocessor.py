import numpy as np
import cv2
import os
import pickle
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import time

class SimplifiedTilePreprocessor:
    def __init__(self, tiles_directory: str):
        """
        Initialize the simplified tile preprocessor.
        
        Args:
            tiles_directory: Path to directory containing tile images
        """
        self.tiles_directory = Path(tiles_directory)
        self.tile_profiles = {}
        self.tile_paths = {}
        
    def load_and_resize_tile(self, tile_path: str, target_size: int = 64) -> np.ndarray:
        """Load tile and resize to standard size."""
        try:
            image = cv2.imread(str(tile_path))
            if image is None:
                raise ValueError(f"Could not load image: {tile_path}")
            
            # Convert BGR to RGB
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Resize to standard size for consistent processing
            image_resized = cv2.resize(image_rgb, (target_size, target_size), 
                                     interpolation=cv2.INTER_AREA)
            
            return image_resized
            
        except Exception as e:
            raise ValueError(f"Error loading {tile_path}: {e}")
    
    def extract_simple_features(self, image: np.ndarray) -> Dict:
        """
        Extract simple but effective features for tile matching.
        
        Focus on features that matter for mosaic quality:
        1. Average color (overall tone)
        2. Color variance (how colorful vs monochrome)
        3. Brightness distribution
        4. Edge density (texture indicator)
        """
        h, w = image.shape[:2]
        
        # 1. Average color - most important for mosaics
        avg_color = np.mean(image.reshape(-1, 3), axis=0)
        
        # 2. Color variance - indicates how "busy" the tile is
        color_std = np.std(image.reshape(-1, 3), axis=0)
        color_variance = np.mean(color_std)
        
        # 3. Brightness statistics
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        brightness_mean = np.mean(gray)
        brightness_std = np.std(gray)
        
        # 4. Edge density (texture measure)
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / (h * w)
        
        # 5. Color distribution in HSV space (better for perceptual matching)
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        hue_mean = np.mean(hsv[:, :, 0])
        sat_mean = np.mean(hsv[:, :, 1])
        val_mean = np.mean(hsv[:, :, 2])
        
        # 6. Quadrant colors for spatial awareness
        quadrant_colors = []
        for i in range(2):
            for j in range(2):
                y1, y2 = i * h // 2, (i + 1) * h // 2
                x1, x2 = j * w // 2, (j + 1) * w // 2
                quad_color = np.mean(image[y1:y2, x1:x2].reshape(-1, 3), axis=0)
                quadrant_colors.extend(quad_color)
        
        return {
            'avg_color': avg_color,
            'color_variance': color_variance,
            'brightness_mean': brightness_mean,
            'brightness_std': brightness_std,
            'edge_density': edge_density,
            'hue_mean': hue_mean,
            'sat_mean': sat_mean,
            'val_mean': val_mean,
            'quadrant_colors': np.array(quadrant_colors),
            'image_data': image  # Store the actual resized image
        }
    
    def process_single_tile(self, tile_path: Path) -> Tuple[str, Dict]:
        """Process a single tile and return its features."""
        try:
            # Load and resize tile
            image = self.load_and_resize_tile(tile_path)
            
            # Extract features
            features = self.extract_simple_features(image)
            
            tile_id = tile_path.stem
            return tile_id, {
                'path': str(tile_path),
                'features': features,
                'image_shape': image.shape
            }
            
        except Exception as e:
            print(f"Error processing {tile_path}: {e}")
            return None, None
    
    def process_all_tiles(self, max_workers: int = 4) -> Dict:
        """
        Process all tiles in parallel for better performance.
        """
        print(f"Processing tiles in: {self.tiles_directory}")
        
        # Get all image files
        image_extensions = ['.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.webp']
        tile_files = []
        for ext in image_extensions:
            tile_files.extend(self.tiles_directory.glob(f"*{ext}"))
            tile_files.extend(self.tiles_directory.glob(f"*{ext.upper()}"))
        
        if not tile_files:
            raise ValueError(f"No image files found in {self.tiles_directory}")
        
        print(f"Found {len(tile_files)} tile images")
        print(f"Using {max_workers} workers for parallel processing")
        
        start_time = time.time()
        processed_count = 0
        
        # Process tiles in parallel
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all tasks
            future_to_path = {executor.submit(self.process_single_tile, path): path 
                             for path in tile_files}
            
            # Collect results
            for future in as_completed(future_to_path):
                tile_id, profile = future.result()
                
                if tile_id and profile:
                    self.tile_profiles[tile_id] = profile
                    self.tile_paths[tile_id] = profile['path']
                    processed_count += 1
                    
                    if processed_count % 50 == 0:
                        elapsed = time.time() - start_time
                        rate = processed_count / elapsed
                        print(f"Processed {processed_count}/{len(tile_files)} tiles "
                              f"({rate:.1f} tiles/sec)")
        
        elapsed_time = time.time() - start_time
        print(f"Successfully processed {processed_count} tiles in {elapsed_time:.1f} seconds")
        print(f"Average: {processed_count/elapsed_time:.1f} tiles/second")
        
        return self.tile_profiles
    
    def create_matching_vectors(self):
        """Create optimized vectors for fast tile matching."""
        print("Creating matching vectors...")
        
        for tile_id, profile in self.tile_profiles.items():
            features = profile['features']
            
            # Create a comprehensive matching vector
            # Weights chosen based on importance for mosaic quality
            matching_vector = np.concatenate([
                features['avg_color'] / 255.0 * 3.0,          # Most important - overall color
                features['quadrant_colors'] / 255.0 * 1.5,    # Spatial color distribution  
                [features['brightness_mean'] / 255.0 * 1.0],  # Brightness
                [features['color_variance'] / 100.0 * 0.5],   # Color variation
                [features['edge_density'] * 0.3],             # Texture
                [features['hue_mean'] / 180.0 * 0.8],         # Hue
                [features['sat_mean'] / 255.0 * 0.6],         # Saturation
            ])
            
            profile['matching_vector'] = matching_vector
        
        print("Matching vectors created")
    
    def find_best_matching_tiles(self, target_features: Dict, top_k: int = 3) -> List[Tuple[str, float]]:
        """
        Find best matching tiles using simple distance metrics.
        Much faster than cosine similarity for this use case.
        """
        if not self.tile_profiles:
            raise ValueError("No tiles processed. Run process_all_tiles() first.")
        
        # Create target vector
        target_vector = np.concatenate([
            target_features['avg_color'] / 255.0 * 3.0,
            target_features['quadrant_colors'] / 255.0 * 1.5,
            [target_features['brightness_mean'] / 255.0 * 1.0],
            [target_features['color_variance'] / 100.0 * 0.5],
            [target_features['edge_density'] * 0.3],
            [target_features['hue_mean'] / 180.0 * 0.8],
            [target_features['sat_mean'] / 255.0 * 0.6],
        ])
        
        # Calculate distances (Euclidean is faster than cosine similarity)
        distances = []
        for tile_id, profile in self.tile_profiles.items():
            tile_vector = profile['matching_vector']
            
            # Euclidean distance (faster than cosine similarity)
            distance = np.linalg.norm(target_vector - tile_vector)
            distances.append((tile_id, 1.0 / (1.0 + distance)))  # Convert to similarity
        
        # Sort by similarity (highest first)
        distances.sort(key=lambda x: x[1], reverse=True)
        return distances[:top_k]
    
    def save_preprocessed_tiles(self, output_path: str = "preprocessed_tiles.pkl"):
        """Save preprocessed tile data."""
        # Remove image data before saving to reduce file size
        save_data = {}
        for tile_id, profile in self.tile_profiles.items():
            save_profile = profile.copy()
            # Remove the actual image data to save space
            if 'features' in save_profile and 'image_data' in save_profile['features']:
                save_profile['features'] = save_profile['features'].copy()
                del save_profile['features']['image_data']
            save_data[tile_id] = save_profile
        
        with open(output_path, 'wb') as f:
            pickle.dump({
                'tile_profiles': save_data,
                'tile_paths': self.tile_paths,
                'tiles_directory': str(self.tiles_directory)
            }, f)
        print(f"Preprocessed tiles saved to: {output_path}")
    
# Example usage
if __name__ == "__main__":
    # Initialize preprocessor
    preprocessor = SimplifiedTilePreprocessor("mixed")
    
    try:
        # Process all tiles
        print("Starting tile preprocessing...")
        start_time = time.time()
        
        tile_profiles = preprocessor.process_all_tiles(max_workers=6)
        
        # Create matching vectors
        preprocessor.create_matching_vectors()
        
        # Save preprocessed data
        preprocessor.save_preprocessed_tiles("mixed.pkl")
        
    except Exception as e:
        print(f"Error during preprocessing: {e}")
        import traceback
        traceback.print_exc()
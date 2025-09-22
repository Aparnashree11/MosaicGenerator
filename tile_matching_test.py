import numpy as np
import cv2
import pickle
from pathlib import Path
import time
from sklearn.neighbors import NearestNeighbors
from typing import Tuple, Dict, Optional
import io
from PIL import Image

class ProductionMosaicCreator:
    def __init__(self):
        self.tile_profiles = {}
        self.tile_paths = {}
        self.tile_ids = []
        self.tile_vectors = None
        self.kd_tree = None
        self.is_loaded = False
    
    #Loads preprocessed tiles from dictionaries
    def load_tile_dataset(self, preprocessed_tiles_data: dict):
        try:
            self.tile_profiles = preprocessed_tiles_data['tile_profiles']
            self.tile_paths = preprocessed_tiles_data['tile_paths']
            
            # Pre-compute tile vectors
            self.tile_ids = list(self.tile_profiles.keys())
            self.tile_vectors = np.array([
                self.tile_profiles[tile_id]['matching_vector'] 
                for tile_id in self.tile_ids
            ])
            
            # Build KD-tree for fast matching
            self.kd_tree = NearestNeighbors(
                n_neighbors=1,
                algorithm='kd_tree',
                metric='euclidean',
                n_jobs=-1
            )
            self.kd_tree.fit(self.tile_vectors)
            
            self.is_loaded = True
            return f"Loaded {len(self.tile_profiles)} tiles successfully"
            
        except Exception as e:
            self.is_loaded = False
            raise Exception(f"Error loading tile dataset: {e}")
    
    #Load preprocessed files from pickle data
    def load_tile_dataset_from_file(self, pkl_path: str):
        try:
            with open(pkl_path, 'rb') as f:
                data = pickle.load(f)
            
            return self.load_tile_dataset(data)
            
        except Exception as e:
            self.is_loaded = False
            raise Exception(f"Error loading from file {pkl_path}: {e}")
    
    # Prepare uploaded image for mosaic creation
    def prepare_image(self, image_input, grid_cells: int = 32) -> Tuple[np.ndarray, int]:
        # Handle different input types
        if isinstance(image_input, str):
            # File path
            image = cv2.imread(image_input)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        elif isinstance(image_input, Image.Image):
            # PIL Image (from Gradio)
            image = np.array(image_input)
            if len(image.shape) == 3 and image.shape[2] == 4:  # RGBA
                image = image[:, :, :3]  # Remove alpha channel
        elif isinstance(image_input, np.ndarray):
            # Numpy array
            image = image_input.copy()
        else:
            raise ValueError("Unsupported image input type")
        
        # Ensure image is in RGB format
        if len(image.shape) != 3 or image.shape[2] != 3:
            raise ValueError("Image must be RGB format")
        
        height, width = image.shape[:2]
        
        # Calculate optimal square crop
        min_dimension = min(height, width)
        cell_size = min_dimension // grid_cells
        final_size = cell_size * grid_cells
        
        # Center crop
        start_y = (height - final_size) // 2
        start_x = (width - final_size) // 2
        
        prepared_image = image[
            start_y:start_y + final_size,
            start_x:start_x + final_size
        ]
        
        return prepared_image, cell_size
    
    # Extract features from an image patch to match tile
    def extract_patch_features(self, patch: np.ndarray) -> np.ndarray:

        h, w = patch.shape[:2]
        
        # 1. Average color
        avg_color = np.mean(patch.reshape(-1, 3), axis=0)
        
        # 2. Quadrant colors for spatial awareness
        quadrant_colors = []
        for i in range(2):
            for j in range(2):
                y1, y2 = i * h // 2, (i + 1) * h // 2
                x1, x2 = j * w // 2, (j + 1) * w // 2
                quad_color = np.mean(patch[y1:y2, x1:x2].reshape(-1, 3), axis=0)
                quadrant_colors.extend(quad_color)
        
        # 3. Basic image details
        gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
        brightness_mean = np.mean(gray)
        color_variance = np.mean(np.std(patch.reshape(-1, 3), axis=0))
        
        # 4. Texture measure
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / (h * w)
        
        # 5. Color space features
        hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
        hue_mean = np.mean(hsv[:, :, 0])
        sat_mean = np.mean(hsv[:, :, 1])
        
        # Create feature vector
        feature_vector = np.concatenate([
            avg_color / 255.0 * 3.0,
            np.array(quadrant_colors) / 255.0 * 1.5,
            [brightness_mean / 255.0 * 1.0],
            [color_variance / 100.0 * 0.5],
            [edge_density * 0.3],
            [hue_mean / 180.0 * 0.8],
            [sat_mean / 255.0 * 0.6],
        ])
        
        return feature_vector
    
    # Extract features from all patches
    def extract_all_features_vectorized(self, grid_patches: np.ndarray) -> np.ndarray:
        num_patches = len(grid_patches)
        h, w = grid_patches.shape[1:3]
        
        # Vectorized average colors
        avg_colors = np.mean(grid_patches.reshape(num_patches, -1, 3), axis=1)
        
        # Vectorized quadrant colors
        quadrant_colors = np.zeros((num_patches, 12))
        for qi in range(2):
            for qj in range(2):
                y1, y2 = qi * h // 2, (qi + 1) * h // 2
                x1, x2 = qj * w // 2, (qj + 1) * w // 2
                quad_idx = qi * 2 + qj
                quad_colors = np.mean(grid_patches[:, y1:y2, x1:x2].reshape(num_patches, -1, 3), axis=1)
                quadrant_colors[:, quad_idx*3:(quad_idx+1)*3] = quad_colors
        
        # Vectorized brightness and other features
        gray_patches = np.array([cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY) for patch in grid_patches])
        brightness_values = np.mean(gray_patches.reshape(num_patches, -1), axis=1)
        
        color_variances = np.array([
            np.mean(np.std(patch.reshape(-1, 3), axis=0)) for patch in grid_patches
        ])
        
        edge_densities = np.array([
            np.sum(cv2.Canny(gray, 50, 150) > 0) / (h * w) for gray in gray_patches
        ])
        
        hsv_patches = np.array([cv2.cvtColor(patch, cv2.COLOR_RGB2HSV) for patch in grid_patches])
        hue_means = np.mean(hsv_patches[:, :, :, 0].reshape(num_patches, -1), axis=1)
        sat_means = np.mean(hsv_patches[:, :, :, 1].reshape(num_patches, -1), axis=1)
        
        # Combine all features
        feature_vectors = np.column_stack([
            avg_colors / 255.0 * 3.0,
            quadrant_colors / 255.0 * 1.5,
            brightness_values.reshape(-1, 1) / 255.0 * 1.0,
            color_variances.reshape(-1, 1) / 100.0 * 0.5,
            edge_densities.reshape(-1, 1) * 0.3,
            hue_means.reshape(-1, 1) / 180.0 * 0.8,
            sat_means.reshape(-1, 1) / 255.0 * 0.6,
        ])
        
        return feature_vectors
    
    # Create mosaic from uploaded image
    def create_mosaic(self, image_input, grid_cells: int = 32, tile_size: int = 64) -> Tuple[np.ndarray, Dict]:

        if not self.is_loaded:
            raise Exception("Tile dataset not loaded. Call load_tile_dataset() first.")
        
        start_time = time.time()
        
        # Prepare image
        prepared_image, cell_size = self.prepare_image(image_input, grid_cells)
        
        # Extract all patches
        grid_patches = []
        for row in range(grid_cells):
            for col in range(grid_cells):
                y_start = row * cell_size
                y_end = y_start + cell_size
                x_start = col * cell_size
                x_end = x_start + cell_size
                patch = prepared_image[y_start:y_end, x_start:x_end]
                grid_patches.append(patch)
        
        grid_patches = np.array(grid_patches)
        
        # Extract features
        feature_vectors = self.extract_all_features_vectorized(grid_patches)
        
        # Find best tiles using KD-tree
        distances, indices = self.kd_tree.kneighbors(feature_vectors, n_neighbors=1)
        best_tile_indices = indices.flatten()
        
        # Assemble mosaic
        mosaic_size = grid_cells * tile_size
        mosaic = np.zeros((mosaic_size, mosaic_size, 3), dtype=np.uint8)
        
        for i, tile_idx in enumerate(best_tile_indices):
            row = i // grid_cells
            col = i % grid_cells
            
            # Get tile
            tile_id = self.tile_ids[tile_idx]
            tile_path = self.tile_paths[tile_id]
            
            # Load tile
            tile_image = cv2.imread(tile_path)
            tile_image = cv2.cvtColor(tile_image, cv2.COLOR_BGR2RGB)
            
            # Resize if needed
            if tile_image.shape[:2] != (tile_size, tile_size):
                tile_image = cv2.resize(tile_image, (tile_size, tile_size), interpolation=cv2.INTER_AREA)
            
            # Place in mosaic
            y_start = row * tile_size
            y_end = y_start + tile_size
            x_start = col * tile_size
            x_end = x_start + tile_size
            
            mosaic[y_start:y_end, x_start:x_end] = tile_image
        
        # Processing details
        processing_time = time.time() - start_time
        processing_info = {
            'processing_time': processing_time,
            'grid_size': f"{grid_cells}x{grid_cells}",
            'total_cells': grid_cells * grid_cells,
            'output_size': f"{mosaic_size}x{mosaic_size}",
            'tile_size': f"{tile_size}x{tile_size}",
            'cells_per_second': (grid_cells * grid_cells) / processing_time
        }
        
        return mosaic, processing_info
    
    # Comparison image
    def create_comparison_image(self, mosaic: np.ndarray, original: np.ndarray) -> np.ndarray:

        # Resize original to match mosaic height
        mosaic_height = mosaic.shape[0]
        aspect_ratio = original.shape[1] / original.shape[0]
        new_width = int(mosaic_height * aspect_ratio)
        original_resized = cv2.resize(original, (new_width, mosaic_height))
        
        # Create comparison
        comparison = np.hstack([original_resized, mosaic])
        
        return comparison
    
    # Save mosaic image
    def save_mosaic_images(self, mosaic: np.ndarray, original: np.ndarray, 
                          output_dir: str = "outputs") -> Dict[str, str]:

        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        timestamp = int(time.time())
        
        # Save mosaic
        mosaic_path = output_path / f"mosaic_{timestamp}.jpg"
        mosaic_bgr = cv2.cvtColor(mosaic, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(mosaic_path), mosaic_bgr)
        
        # Save comparison
        comparison = self.create_comparison_image(mosaic, original)
        comparison_path = output_path / f"comparison_{timestamp}.jpg"
        comparison_bgr = cv2.cvtColor(comparison, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(comparison_path), comparison_bgr)
        
        return {
            'mosaic': str(mosaic_path),
            'comparison': str(comparison_path)
        }
    
    # Convert numpy array to PIL Image
    def convert_to_pil(self, image_array: np.ndarray) -> Image.Image:
 
        return Image.fromarray(image_array.astype(np.uint8))
    
    # Get Processing Info
    def get_processing_stats(self) -> Dict:
        if not self.is_loaded:
            return {"error": "No tiles loaded"}
        
        return {
            "total_tiles": len(self.tile_profiles),
            "tile_sources": list(set([
                tile_id.split('_')[0] for tile_id in self.tile_ids
            ])),
            "ready_for_processing": True
        }
    
    # Loop based mosaic for time comparison
    def create_mosaic_loop_based(self, image_input, grid_cells: int = 32, tile_size: int = 64) -> Tuple[np.ndarray, Dict]:
        if not self.is_loaded:
            raise Exception("Tile dataset not loaded.")
        
        start_time = time.time()
        
        # Prepare image
        prepared_image, cell_size = self.prepare_image(image_input, grid_cells)
        
        # Create output mosaic
        mosaic_size = grid_cells * tile_size
        mosaic = np.zeros((mosaic_size, mosaic_size, 3), dtype=np.uint8)
        
        print(f"Processing {grid_cells}x{grid_cells} grid using LOOP-BASED matching...")
        
        # Process each grid cell individually
        for row in range(grid_cells):
            for col in range(grid_cells):
                # Extract patch
                y_start = row * cell_size
                y_end = y_start + cell_size
                x_start = col * cell_size
                x_end = x_start + cell_size
                patch = prepared_image[y_start:y_end, x_start:x_end]
                
                # Extract features for this patch
                patch_features = self.extract_patch_features(patch)
                
                # Find best matching tile (loop through all tiles)
                best_distance = float('inf')
                best_tile_idx = 0
                
                for i, tile_vector in enumerate(self.tile_vectors):
                    # Calculate Euclidean distance
                    distance = np.linalg.norm(patch_features - tile_vector)
                    
                    if distance < best_distance:
                        best_distance = distance
                        best_tile_idx = i
                
                # Load and place the best tile
                tile_id = self.tile_ids[best_tile_idx]
                tile_path = self.tile_paths[tile_id]
                
                tile_image = cv2.imread(tile_path)
                tile_image = cv2.cvtColor(tile_image, cv2.COLOR_BGR2RGB)
                
                if tile_image.shape[:2] != (tile_size, tile_size):
                    tile_image = cv2.resize(tile_image, (tile_size, tile_size))
                
                # Place in mosaic
                mosaic_y_start = row * tile_size
                mosaic_y_end = mosaic_y_start + tile_size
                mosaic_x_start = col * tile_size
                mosaic_x_end = mosaic_x_start + tile_size
                
                mosaic[mosaic_y_start:mosaic_y_end, mosaic_x_start:mosaic_x_end] = tile_image
            
            # Progress update
            if (row + 1) % 8 == 0:
                progress = ((row + 1) / grid_cells) * 100
                print(f"  Progress: {progress:.1f}%")
        
        processing_time = time.time() - start_time
        
        processing_info = {
            'processing_time': processing_time,
            'grid_size': f"{grid_cells}x{grid_cells}",
            'total_cells': grid_cells * grid_cells,
            'output_size': f"{mosaic_size}x{mosaic_size}",
            'cells_per_second': (grid_cells * grid_cells) / processing_time,
            'method': 'loop_based'
        }
        
        print(f"Loop-based processing completed in {processing_time:.2f} seconds")
        
        return mosaic, processing_info

# Factory function for Gradio integration
def create_mosaic_generator(tile_dataset_path: str) -> ProductionMosaicCreator:
    creator = ProductionMosaicCreator()
    creator.load_tile_dataset_from_file(tile_dataset_path)
    return creator

# Gradio-compatible functions
def generate_mosaic(image_input, grid_size: int, tile_dataset_path: str, 
                   save_outputs: bool = False) -> Tuple[Image.Image, str, Optional[str]]:
    try:
        # Create mosaic generator
        creator = ProductionMosaicCreator()
        load_message = creator.load_tile_dataset_from_file(tile_dataset_path)
        
        # Generate mosaic
        mosaic_array, processing_info = creator.create_mosaic(
            image_input, 
            grid_cells=grid_size,
            tile_size=64
        )
        
        # Convert to PIL for Gradio
        mosaic_pil = creator.convert_to_pil(mosaic_array)
        
        # Create info text
        info_text = f"""Mosaic Generation Complete!
        
        Processing Time: {processing_info['processing_time']:.2f} seconds
        Grid Size: {processing_info['grid_size']}
        Total Cells: {processing_info['total_cells']:,}
        Output Size: {processing_info['output_size']}
        Processing Speed: {processing_info['cells_per_second']:.1f} cells/second

        {load_message}"""
        
        # Save files
        saved_files = None
        if save_outputs:
            prepared_image, _ = creator.prepare_image(image_input, grid_size)
            file_paths = creator.save_mosaic_images(mosaic_array, prepared_image)
            saved_files = file_paths['comparison']
            info_text += f"\n\nFiles saved:\nMosaic: {file_paths['mosaic']}\nComparison: {file_paths['comparison']}"
        
        return mosaic_pil, info_text, saved_files
        
    except Exception as e:
        error_msg = f"Error generating mosaic: {str(e)}"
        return None, error_msg, None
    

def generate_comparison(image_input, grid_size: int, tile_dataset_path: str) -> Tuple[Image.Image, str]:
    try:
        # Create mosaic
        creator = ProductionMosaicCreator()
        creator.load_tile_dataset_from_file(tile_dataset_path)
        
        # Prepare original image
        prepared_image, _ = creator.prepare_image(image_input, grid_size)
        
        # Generate mosaic
        mosaic_array, processing_info = creator.create_mosaic(
            image_input,
            grid_cells=grid_size,
            tile_size=64
        )
        
        # Create comparison
        comparison_array = creator.create_comparison_image(mosaic_array, prepared_image)
        comparison_pil = creator.convert_to_pil(comparison_array)
        
        info_text = f"Comparison generated in {processing_info['processing_time']:.2f} seconds"
        
        return comparison_pil, info_text
        
    except Exception as e:
        error_msg = f"Error generating comparison: {str(e)}"
        return None, error_msg
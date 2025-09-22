import numpy as np
import cv2
import os
import time
import json
from pathlib import Path
from typing import List, Dict, Tuple
import matplotlib.pyplot as plt
import seaborn as sns
from tile_matching_test import ProductionMosaicCreator
import pandas as pd

class MosaicEvaluator:
    def __init__(self, images_directory: str, tile_dataset_path: str, output_dir: str = "evaluation_results"):
        """
        Initialize the mosaic evaluation system.
        
        Args:
            images_directory: Directory containing test images
            tile_dataset_path: Path to preprocessed tile dataset
            output_dir: Directory to save evaluation results
        """
        self.images_directory = Path(images_directory)
        self.tile_dataset_path = tile_dataset_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Initialize mosaic creator
        self.creator = ProductionMosaicCreator()
        self.creator.load_tile_dataset_from_file(tile_dataset_path)
        
        # Test configurations
        self.grid_sizes = [16, 32, 64]
        self.tile_size = 64
        
        # Results storage
        self.results = []
        
    def load_and_prepare_test_images(self, max_images: int = 20) -> List[Dict]:
        """
        Load and prepare test images, cropping them for each grid size.
        
        Args:
            max_images: Maximum number of images to load
            
        Returns:
            List of dictionaries containing prepared image data
        """
        print(f"Loading and preparing test images from: {self.images_directory}")
        
        # Supported image formats
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp']
        
        image_paths = []
        for ext in image_extensions:
            image_paths.extend(self.images_directory.glob(f"*{ext}"))
            image_paths.extend(self.images_directory.glob(f"*{ext.upper()}"))
        
        # Limit to max_images
        image_paths = image_paths[:max_images]
        
        if len(image_paths) == 0:
            raise ValueError(f"No images found in {self.images_directory}")
        
        print(f"Found {len(image_paths)} test images")
        
        # Load and prepare each image for all grid sizes
        prepared_images = []
        
        for image_path in image_paths:
            try:
                # Load original image
                original = cv2.imread(str(image_path))
                original = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
                
                image_data = {
                    'image_name': image_path.name,
                    'image_path': str(image_path),
                    'original_size': f"{original.shape[1]}x{original.shape[0]}",
                    'prepared_images': {}
                }
                
                # Prepare image for each grid size (crop to fit grid)
                for grid_size in self.grid_sizes:
                    prepared_img, cell_size = self.creator.prepare_image(original, grid_size)
                    image_data['prepared_images'][grid_size] = {
                        'image': prepared_img,
                        'cell_size': cell_size,
                        'final_size': f"{prepared_img.shape[1]}x{prepared_img.shape[0]}"
                    }
                
                prepared_images.append(image_data)
                print(f"  Prepared: {image_path.name} for all grid sizes")
                
            except Exception as e:
                print(f"  Error preparing {image_path.name}: {e}")
                continue
        
        print(f"Successfully prepared {len(prepared_images)} images for testing")
        return prepared_images
    
    def calculate_mse_color_similarity(self, original: np.ndarray, mosaic: np.ndarray) -> Dict:
        """
        Calculate MSE and Color Histogram Correlation for mosaic evaluation.
        
        Args:
            original: Original image array
            mosaic: Mosaic image array
            
        Returns:
            Dictionary with MSE, color correlation, and combined score
        """
        # Ensure same size
        if original.shape != mosaic.shape:
            mosaic_h, mosaic_w = mosaic.shape[:2]
            original_resized = cv2.resize(original, (mosaic_w, mosaic_h))
        else:
            original_resized = original
        
        # 1. Calculate MSE (Mean Squared Error)
        mse_score = np.mean((original_resized.astype(float) - mosaic.astype(float)) ** 2)
        
        # 2. Calculate Color Histogram Correlation
        color_correlations = []
        for channel in range(3):  # R, G, B channels
            hist_orig = cv2.calcHist([original_resized], [channel], None, [64], [0, 256])
            hist_mosaic = cv2.calcHist([mosaic], [channel], None, [64], [0, 256])
            
            # Normalize histograms
            hist_orig = hist_orig.flatten() / (hist_orig.sum() + 1e-7)
            hist_mosaic = hist_mosaic.flatten() / (hist_mosaic.sum() + 1e-7)
            
            # Calculate correlation
            correlation = np.corrcoef(hist_orig, hist_mosaic)[0, 1]
            color_correlations.append(correlation if not np.isnan(correlation) else 0)
        
        color_correlation = np.mean(color_correlations)
        
        # 3. Normalize MSE to 0-1 scale (lower MSE = higher similarity)
        # For 8-bit images, max possible MSE is 255^2 = 65025
        normalized_mse_similarity = 1.0 - (mse_score / 65025.0)
        normalized_mse_similarity = np.clip(normalized_mse_similarity, 0, 1)
        
        # 4. Combined similarity score
        # Weight color correlation more heavily since it's more relevant for mosaics
        combined_similarity = (
            color_correlation * 0.7 +           # 70% color distribution
            normalized_mse_similarity * 0.3     # 30% pixel accuracy
        )
        
        return {
            'mse': mse_score,
            'normalized_mse_similarity': normalized_mse_similarity,
            'color_histogram_correlation': color_correlation,
            'combined_similarity_score': combined_similarity
        }
    
    def calculate_perceptual_hash_similarity(self, original: np.ndarray, mosaic: np.ndarray) -> float:
        """
        Calculate perceptual hash similarity for overall image likeness.
        
        Returns:
            Perceptual similarity score (0-1, higher is better)
        """
        try:
            import imagehash
            from PIL import Image
            
            # Convert to PIL
            orig_pil = Image.fromarray(original)
            mosaic_pil = Image.fromarray(mosaic)
            
            # Calculate perceptual hashes
            orig_hash = imagehash.phash(orig_pil, hash_size=16)
            mosaic_hash = imagehash.phash(mosaic_pil, hash_size=16)
            
            # Calculate similarity (lower hash difference = higher similarity)
            hash_diff = orig_hash - mosaic_hash
            max_diff = 16 * 16  # Maximum possible difference
            similarity = 1.0 - (hash_diff / max_diff)
            
            return similarity
            
        except ImportError:
            print("  Warning: imagehash not available, skipping perceptual hash")
            return 0.0
    
    def evaluate_single_image(self, image_data: Dict) -> Dict:
        """
        Evaluate mosaic generation for a single prepared image across all grid sizes.
        
        Args:
            image_data: Dictionary containing prepared image data
            
        Returns:
            Dictionary with evaluation results
        """
        print(f"\nEvaluating: {image_data['image_name']}")
        
        image_results = {
            'image_name': image_data['image_name'],
            'image_path': image_data['image_path'],
            'original_size': image_data['original_size'],
            'grid_results': {}
        }
        
        # Test each grid size using prepared images
        for grid_size in self.grid_sizes:
            print(f"  Testing {grid_size}x{grid_size} grid...")
            
            try:
                # Use pre-prepared image for this grid size
                prepared_image = image_data['prepared_images'][grid_size]['image']
                cell_size = image_data['prepared_images'][grid_size]['cell_size']
                
                # Generate mosaic
                start_time = time.time()
                mosaic, processing_info = self.creator.create_mosaic(
                    prepared_image,  # Use prepared image instead of path
                    grid_cells=grid_size,
                    tile_size=self.tile_size
                )
                processing_time = time.time() - start_time
                
                # Calculate similarity metrics
                similarity_metrics = self.calculate_mse_color_similarity(prepared_image, mosaic)
                perceptual_similarity = self.calculate_perceptual_hash_similarity(prepared_image, mosaic)
                
                # Store results
                grid_result = {
                    'processing_time': processing_time,
                    'mse': similarity_metrics['mse'],
                    'mse_similarity': similarity_metrics['normalized_mse_similarity'],
                    'color_correlation': similarity_metrics['color_histogram_correlation'],
                    'combined_similarity': similarity_metrics['combined_similarity_score'],
                    'perceptual_similarity': perceptual_similarity,
                    'mosaic_size': f"{mosaic.shape[1]}x{mosaic.shape[0]}",
                    'total_cells': grid_size * grid_size,
                    'cells_per_second': (grid_size * grid_size) / processing_time,
                    'cell_size': f"{cell_size}x{cell_size}",
                    'prepared_size': image_data['prepared_images'][grid_size]['final_size']
                }
                
                image_results['grid_results'][f"{grid_size}x{grid_size}"] = grid_result
                
                print(f"    Time: {processing_time:.2f}s, Combined Similarity: {similarity_metrics['combined_similarity_score']:.4f}")
                print(f"    MSE: {similarity_metrics['mse']:.1f}, Color Corr: {similarity_metrics['color_histogram_correlation']:.4f}")
                
                # Save example images for first few tests
                if len(self.results) < 5:
                    self._save_example_images(mosaic, prepared_image, 
                                            Path(image_data['image_path']).stem, grid_size)
                
            except Exception as e:
                print(f"    Error: {e}")
                image_results['grid_results'][f"{grid_size}x{grid_size}"] = {
                    'error': str(e)
                }
        
        return image_results
    
    def _save_example_images(self, mosaic: np.ndarray, original: np.ndarray, 
                           image_name: str, grid_size: int):
        """Save example images for visual inspection."""
        examples_dir = self.output_dir / "examples"
        examples_dir.mkdir(exist_ok=True)
        
        # Save mosaic
        mosaic_path = examples_dir / f"{image_name}_{grid_size}x{grid_size}_mosaic.jpg"
        mosaic_bgr = cv2.cvtColor(mosaic, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(mosaic_path), mosaic_bgr)
        
        # Save comparison
        comparison = self.creator.create_comparison_image(mosaic, original)
        comparison_path = examples_dir / f"{image_name}_{grid_size}x{grid_size}_comparison.jpg"
        comparison_bgr = cv2.cvtColor(comparison, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(comparison_path), comparison_bgr)
    
    def run_full_evaluation(self, max_images: int = 20) -> Dict:
        """
        Run complete evaluation on all test images.
        
        Args:
            max_images: Maximum number of images to test
            
        Returns:
            Complete evaluation results
        """
        print("="*70)
        print("MOSAIC PROGRAM EVALUATION")
        print("="*70)
        print(f"Test images: up to {max_images}")
        print(f"Grid sizes: {self.grid_sizes}")
        print(f"Tile size: {self.tile_size}x{self.tile_size}")
        print(f"Evaluation metrics: MSE + Color Histogram Correlation")
        print(f"Tile dataset: {self.tile_dataset_path}")
        print(f"Output directory: {self.output_dir}")
        
        # Load and prepare test images
        prepared_images = self.load_and_prepare_test_images(max_images)
        
        # Evaluate each prepared image
        total_start_time = time.time()
        
        for i, image_data in enumerate(prepared_images):
            print(f"\n[{i+1}/{len(prepared_images)}] Processing: {image_data['image_name']}")
            
            try:
                image_result = self.evaluate_single_image(image_data)
                self.results.append(image_result)
            except Exception as e:
                print(f"  Error processing {image_data['image_name']}: {e}")
                continue
        
        total_evaluation_time = time.time() - total_start_time
        
        # Calculate aggregate statistics
        aggregate_stats = self._calculate_aggregate_statistics()
        
        # Create comprehensive report
        evaluation_report = {
            'evaluation_metadata': {
                'total_images_tested': len(self.results),
                'total_evaluation_time': total_evaluation_time,
                'grid_sizes_tested': self.grid_sizes,
                'tile_size': self.tile_size,
                'tile_dataset': self.tile_dataset_path,
                'evaluation_date': time.strftime('%Y-%m-%d %H:%M:%S'),
                'metrics_used': ['MSE', 'Color Histogram Correlation', 'Combined Similarity', 'Perceptual Hash']
            },
            'aggregate_statistics': aggregate_stats,
            'individual_results': self.results
        }
        
        # Save results
        self._save_evaluation_results(evaluation_report)
        
        # Print summary
        self._print_evaluation_summary(aggregate_stats, total_evaluation_time)
        
        return evaluation_report
    
    def _calculate_aggregate_statistics(self) -> Dict:
        """Calculate aggregate statistics across all images and grid sizes."""
        print("\nCalculating aggregate statistics...")
        
        aggregate_stats = {}
        
        for grid_size in self.grid_sizes:
            grid_key = f"{grid_size}x{grid_size}"
            
            # Collect data for this grid size
            processing_times = []
            mse_scores = []
            mse_similarities = []
            color_correlations = []
            combined_similarities = []
            perceptual_similarities = []
            cells_per_second = []
            
            for result in self.results:
                if grid_key in result['grid_results']:
                    grid_data = result['grid_results'][grid_key]
                    if 'error' not in grid_data:
                        processing_times.append(grid_data['processing_time'])
                        mse_scores.append(grid_data['mse'])
                        mse_similarities.append(grid_data['mse_similarity'])
                        color_correlations.append(grid_data['color_correlation'])
                        combined_similarities.append(grid_data['combined_similarity'])
                        perceptual_similarities.append(grid_data['perceptual_similarity'])
                        cells_per_second.append(grid_data['cells_per_second'])
            
            if processing_times:  # Only if we have valid data
                aggregate_stats[grid_key] = {
                    'count': len(processing_times),
                    'avg_processing_time': np.mean(processing_times),
                    'std_processing_time': np.std(processing_times),
                    'avg_mse': np.mean(mse_scores),
                    'avg_mse_similarity': np.mean(mse_similarities),
                    'std_mse_similarity': np.std(mse_similarities),
                    'avg_color_correlation': np.mean(color_correlations),
                    'std_color_correlation': np.std(color_correlations),
                    'min_color_correlation': np.min(color_correlations),
                    'max_color_correlation': np.max(color_correlations),
                    'avg_combined_similarity': np.mean(combined_similarities),
                    'std_combined_similarity': np.std(combined_similarities),
                    'min_combined_similarity': np.min(combined_similarities),
                    'max_combined_similarity': np.max(combined_similarities),
                    'avg_perceptual_similarity': np.mean(perceptual_similarities),
                    'avg_cells_per_second': np.mean(cells_per_second),
                    'total_cells': grid_size * grid_size
                }
            else:
                aggregate_stats[grid_key] = {
                    'count': 0,
                    'error': 'No successful evaluations'
                }
        
        return aggregate_stats
    
    def _save_evaluation_results(self, evaluation_report: Dict):
        """Save evaluation results in multiple formats."""
        
        # Save complete JSON report
        json_path = self.output_dir / "evaluation_report.json"
        with open(json_path, 'w') as f:
            json.dump(evaluation_report, f, indent=2, default=str)
        
        # Save summary CSV
        csv_data = []
        for result in self.results:
            for grid_key, grid_data in result['grid_results'].items():
                if 'error' not in grid_data:
                    csv_data.append({
                        'image_name': result['image_name'],
                        'grid_size': grid_key,
                        'processing_time': grid_data['processing_time'],
                        'mse': grid_data['mse'],
                        'mse_similarity': grid_data['mse_similarity'],
                        'color_correlation': grid_data['color_correlation'],
                        'combined_similarity': grid_data['combined_similarity'],
                        'perceptual_similarity': grid_data['perceptual_similarity'],
                        'cells_per_second': grid_data['cells_per_second'],
                        'total_cells': grid_data['total_cells']
                    })
        
        df = pd.DataFrame(csv_data)
        csv_path = self.output_dir / "evaluation_summary.csv"
        df.to_csv(csv_path, index=False)
        
        # Create visualizations
        self._create_evaluation_plots(evaluation_report['aggregate_statistics'])
        
        print(f"\nResults saved:")
        print(f"  📊 JSON report: {json_path}")
        print(f"  📈 Plots: evaluation_plots.png")
        print(f"  📋 CSV data: {csv_path}")
    
    def _create_evaluation_plots(self, aggregate_stats: Dict):
        """Create comprehensive visualization plots for evaluation results."""
        
        # Prepare data for plotting
        grid_sizes = []
        avg_times = []
        avg_combined_sim = []
        avg_color_corr = []
        avg_mse_sim = []
        cells_per_sec = []
        
        for grid_key, stats in aggregate_stats.items():
            if 'error' not in stats:
                grid_size = int(grid_key.split('x')[0])
                grid_sizes.append(grid_size)
                avg_times.append(stats['avg_processing_time'])
                avg_combined_sim.append(stats['avg_combined_similarity'])
                avg_color_corr.append(stats['avg_color_correlation'])
                avg_mse_sim.append(stats['avg_mse_similarity'])
                cells_per_sec.append(stats['avg_cells_per_second'])
        
        # Create comprehensive plots
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Mosaic Program Evaluation Results (MSE + Color Correlation)', fontsize=16, fontweight='bold')
        
        # 1. Combined Similarity vs Grid Size
        axes[0, 0].plot(grid_sizes, avg_combined_sim, 'bo-', linewidth=2, markersize=8)
        axes[0, 0].set_xlabel('Grid Size')
        axes[0, 0].set_ylabel('Combined Similarity Score')
        axes[0, 0].set_title('Overall Similarity vs Grid Size')
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].set_ylim(0, 1)
        
        for x, y in zip(grid_sizes, avg_combined_sim):
            axes[0, 0].annotate(f'{y:.3f}', (x, y), textcoords="offset points", 
                              xytext=(0,10), ha='center')
        
        # 2. Color Histogram Correlation vs Grid Size
        axes[0, 1].plot(grid_sizes, avg_color_corr, 'go-', linewidth=2, markersize=8)
        axes[0, 1].set_xlabel('Grid Size')
        axes[0, 1].set_ylabel('Color Histogram Correlation')
        axes[0, 1].set_title('Color Distribution Similarity')
        axes[0, 1].grid(True, alpha=0.3)
        axes[0, 1].set_ylim(0, 1)
        
        for x, y in zip(grid_sizes, avg_color_corr):
            axes[0, 1].annotate(f'{y:.3f}', (x, y), textcoords="offset points", 
                              xytext=(0,10), ha='center')
        
        # 3. MSE Similarity vs Grid Size
        axes[0, 2].plot(grid_sizes, avg_mse_sim, 'ro-', linewidth=2, markersize=8)
        axes[0, 2].set_xlabel('Grid Size')
        axes[0, 2].set_ylabel('MSE Similarity Score')
        axes[0, 2].set_title('Pixel-Level Accuracy')
        axes[0, 2].grid(True, alpha=0.3)
        axes[0, 2].set_ylim(0, 1)
        
        for x, y in zip(grid_sizes, avg_mse_sim):
            axes[0, 2].annotate(f'{y:.3f}', (x, y), textcoords="offset points", 
                              xytext=(0,10), ha='center')
        
        # 4. Processing Time vs Grid Size
        axes[1, 0].plot(grid_sizes, avg_times, 'mo-', linewidth=2, markersize=8)
        axes[1, 0].set_xlabel('Grid Size')
        axes[1, 0].set_ylabel('Processing Time (seconds)')
        axes[1, 0].set_title('Processing Performance')
        axes[1, 0].grid(True, alpha=0.3)
        
        for x, y in zip(grid_sizes, avg_times):
            axes[1, 0].annotate(f'{y:.2f}s', (x, y), textcoords="offset points", 
                              xytext=(0,10), ha='center')
        
        # 5. Throughput (Cells/Second)
        axes[1, 1].plot(grid_sizes, cells_per_sec, 'co-', linewidth=2, markersize=8)
        axes[1, 1].set_xlabel('Grid Size')
        axes[1, 1].set_ylabel('Cells Processed per Second')
        axes[1, 1].set_title('Processing Throughput')
        axes[1, 1].grid(True, alpha=0.3)
        
        for x, y in zip(grid_sizes, cells_per_sec):
            axes[1, 1].annotate(f'{y:.0f}', (x, y), textcoords="offset points", 
                              xytext=(0,10), ha='center')
        
        # 6. Similarity Distribution (Box Plot)
        similarity_by_grid = []
        grid_labels = []
        
        for grid_key, stats in aggregate_stats.items():
            if 'error' not in stats:
                # Collect all combined similarity scores for this grid size
                grid_similarities = []
                for result in self.results:
                    if grid_key in result['grid_results']:
                        grid_data = result['grid_results'][grid_key]
                        if 'error' not in grid_data:
                            grid_similarities.append(grid_data['combined_similarity'])
                
                if grid_similarities:
                    similarity_by_grid.append(grid_similarities)
                    grid_labels.append(grid_key)
        
        if similarity_by_grid:
            axes[1, 2].boxplot(similarity_by_grid, labels=grid_labels)
            axes[1, 2].set_xlabel('Grid Size')
            axes[1, 2].set_ylabel('Combined Similarity Score')
            axes[1, 2].set_title('Similarity Score Distribution')
            axes[1, 2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save plot
        plot_path = self.output_dir / "evaluation_plots.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return plot_path
    
    def _print_evaluation_summary(self, aggregate_stats: Dict, total_time: float):
        """Print comprehensive evaluation summary."""
        
        print(f"\n{'='*80}")
        print("EVALUATION SUMMARY")
        print(f"{'='*80}")
        print(f"Total evaluation time: {total_time/60:.1f} minutes")
        print(f"Images successfully processed: {len(self.results)}")
        
        print(f"\nPERFORMANCE BY GRID SIZE:")
        print("-" * 80)
        print(f"{'Grid':>8} {'Time':>8} {'Combined':>9} {'Color':>7} {'MSE':>7} {'Cells/Sec':>10}")
        print(f"{'Size':>8} {'(sec)':>8} {'Similar':>9} {'Corr':>7} {'Sim':>7} {'':>10}")
        print("-" * 80)
        
        for grid_key in [f"{size}x{size}" for size in self.grid_sizes]:
            if grid_key in aggregate_stats and 'error' not in aggregate_stats[grid_key]:
                stats = aggregate_stats[grid_key]
                print(f"{grid_key:>8} {stats['avg_processing_time']:>7.2f} "
                      f"{stats['avg_combined_similarity']:>8.4f} "
                      f"{stats['avg_color_correlation']:>6.4f} "
                      f"{stats['avg_mse_similarity']:>6.4f} "
                      f"{stats['avg_cells_per_second']:>9.1f}")
        
        print(f"\nKEY FINDINGS:")
        print("-" * 40)
        
        # Find best performing configurations
        best_similarity_grid = max(aggregate_stats.items(), 
                                 key=lambda x: x[1].get('avg_combined_similarity', 0) if 'error' not in x[1] else 0)
        fastest_grid = min(aggregate_stats.items(),
                         key=lambda x: x[1].get('avg_processing_time', float('inf')) if 'error' not in x[1] else float('inf'))
        best_color_grid = max(aggregate_stats.items(),
                            key=lambda x: x[1].get('avg_color_correlation', 0) if 'error' not in x[1] else 0)
        
        print(f"Best overall similarity: {best_similarity_grid[0]} (Score: {best_similarity_grid[1].get('avg_combined_similarity', 0):.4f})")
        print(f"Best color matching: {best_color_grid[0]} (Correlation: {best_color_grid[1].get('avg_color_correlation', 0):.4f})")
        print(f"Fastest processing: {fastest_grid[0]} ({fastest_grid[1].get('avg_processing_time', 0):.2f}s avg)")
        
        print(f"\nEFFICIENCY ANALYSIS:")
        print("-" * 30)
        
        # Calculate efficiency (similarity per second)
        for grid_key in [f"{size}x{size}" for size in self.grid_sizes]:
            if grid_key in aggregate_stats and 'error' not in aggregate_stats[grid_key]:
                stats = aggregate_stats[grid_key]
                efficiency = stats['avg_combined_similarity'] / stats['avg_processing_time']
                print(f"{grid_key} efficiency (similarity/second): {efficiency:.4f}")
        
        print(f"\nMETRIC INTERPRETATION:")
        print("-" * 25)
        print("Combined Similarity: 0.8+ = Excellent, 0.7-0.8 = Good, 0.6-0.7 = Fair")
        print("Color Correlation: 0.9+ = Excellent, 0.8-0.9 = Good, 0.7-0.8 = Fair")
        print("MSE Similarity: 0.8+ = Excellent, 0.6-0.8 = Good, 0.4-0.6 = Fair")
    
    def generate_detailed_report(self) -> str:
        """Generate a detailed text report."""
        
        report_path = self.output_dir / "detailed_evaluation_report.txt"
        
        with open(report_path, 'w') as f:
            f.write("MOSAIC PROGRAM DETAILED EVALUATION REPORT\n")
            f.write("="*60 + "\n\n")
            
            f.write(f"Evaluation Date: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Total Images Tested: {len(self.results)}\n")
            f.write(f"Grid Sizes: {', '.join([f'{size}x{size}' for size in self.grid_sizes])}\n")
            f.write(f"Evaluation Metrics: MSE + Color Histogram Correlation\n")
            f.write(f"Tile Dataset: {self.tile_dataset_path}\n\n")
            
            f.write("METRIC DEFINITIONS:\n")
            f.write("-" * 25 + "\n")
            f.write("MSE: Mean Squared Error (lower = more similar)\n")
            f.write("Color Correlation: Histogram correlation (0-1, higher = better color match)\n")
            f.write("Combined Similarity: Weighted combination (0-1, higher = more similar)\n")
            f.write("Perceptual Similarity: Hash-based overall likeness (0-1, higher = better)\n\n")
            
            f.write("AGGREGATE RESULTS:\n")
            f.write("-" * 40 + "\n")
            
            aggregate_stats = self._calculate_aggregate_statistics()
            
            for grid_key in [f"{size}x{size}" for size in self.grid_sizes]:
                if grid_key in aggregate_stats and 'error' not in aggregate_stats[grid_key]:
                    stats = aggregate_stats[grid_key]
                    f.write(f"\n{grid_key} Grid Results:\n")
                    f.write(f"  Images processed: {stats['count']}\n")
                    f.write(f"  Average Combined Similarity: {stats['avg_combined_similarity']:.4f} (±{stats['std_combined_similarity']:.4f})\n")
                    f.write(f"  Average Color Correlation: {stats['avg_color_correlation']:.4f} (±{stats['std_color_correlation']:.4f})\n")
                    f.write(f"  Color Correlation Range: {stats['min_color_correlation']:.4f} - {stats['max_color_correlation']:.4f}\n")
                    f.write(f"  Average MSE Similarity: {stats['avg_mse_similarity']:.4f} (±{stats['std_mse_similarity']:.4f})\n")
                    f.write(f"  Average Processing Time: {stats['avg_processing_time']:.2f}s (±{stats['std_processing_time']:.2f}s)\n")
                    f.write(f"  Processing Performance: {stats['avg_cells_per_second']:.1f} cells/second\n")
            
            f.write(f"\nINDIVIDUAL IMAGE RESULTS:\n")
            f.write("-" * 40 + "\n")
            
            for result in self.results:
                f.write(f"\n{result['image_name']} ({result['original_size']}):\n")
                for grid_key, grid_data in result['grid_results'].items():
                    if 'error' not in grid_data:
                        f.write(f"  {grid_key}: Combined={grid_data['combined_similarity']:.4f}, "
                               f"Color={grid_data['color_correlation']:.4f}, "
                               f"MSE={grid_data['mse_similarity']:.4f}, "
                               f"Time={grid_data['processing_time']:.2f}s\n")
        
        print(f"Detailed report saved: {report_path}")
        return str(report_path)

# Standalone evaluation function for easy use
def evaluate_mosaic_program(images_directory: str, tile_dataset_path: str, 
                          max_images: int = 20, output_dir: str = "evaluation_results") -> Dict:
    """
    Standalone function to evaluate the mosaic program.
    
    Args:
        images_directory: Directory containing test images
        tile_dataset_path: Path to preprocessed tile dataset
        max_images: Maximum number of images to test
        output_dir: Directory to save results
        
    Returns:
        Complete evaluation results
    """
    evaluator = MosaicEvaluator(images_directory, tile_dataset_path, output_dir)
    return evaluator.run_full_evaluation(max_images)

# Example usage
if __name__ == "__main__":
    # Configuration
    IMAGES_DIRECTORY = "test"      # Directory with your 20 test images
    TILE_DATASET_PATH = "nature.pkl"  # Your preprocessed tiles
    MAX_IMAGES = 20                       # Number of images to test
    OUTPUT_DIR = "mosaic_evaluation"      # Where to save results
    
    print("MOSAIC PROGRAM EVALUATION SCRIPT")
    print("Using MSE + Color Histogram Correlation Metrics")
    print("="*60)
    print(f"Configuration:")
    print(f"  Test images: {IMAGES_DIRECTORY}")
    print(f"  Tile dataset: {TILE_DATASET_PATH}")
    print(f"  Max images: {MAX_IMAGES}")
    print(f"  Output: {OUTPUT_DIR}")
    print(f"  Grid sizes: 16x16, 32x32, 64x64")
    print(f"  Metrics: MSE, Color Correlation, Combined Score, Perceptual Hash")
    
    # Validate inputs
    if not Path(IMAGES_DIRECTORY).exists():
        print(f"\nError: Images directory '{IMAGES_DIRECTORY}' not found!")
        print("Please create the directory and add your 20 test images.")
        exit(1)
    
    if not Path(TILE_DATASET_PATH).exists():
        print(f"\nError: Tile dataset '{TILE_DATASET_PATH}' not found!")
        print("Please run the tile preprocessor first.")
        exit(1)
    
    try:
        # Run evaluation
        print(f"\nStarting comprehensive evaluation...")
        results = evaluate_mosaic_program(
            IMAGES_DIRECTORY,
            TILE_DATASET_PATH, 
            MAX_IMAGES,
            OUTPUT_DIR
        )
        
        print(f"\n✅ EVALUATION COMPLETED SUCCESSFULLY!")
        print(f"\nCheck the '{OUTPUT_DIR}' directory for:")
        print(f"  📊 evaluation_report.json - Complete numerical results")
        print(f"  📈 evaluation_plots.png - Performance and similarity charts") 
        print(f"  📋 evaluation_summary.csv - Data for spreadsheet analysis")
        print(f"  📄 detailed_evaluation_report.txt - Human-readable summary")
        print(f"  📸 examples/ - First 5 mosaics for visual inspection")
        
        print(f"\nKey metrics to focus on:")
        print(f"  🎯 Combined Similarity Score (0-1): Overall image likeness")
        print(f"  🎨 Color Histogram Correlation (0-1): Color distribution match")
        print(f"  📐 MSE Similarity (0-1): Pixel-level accuracy")
        
    except FileNotFoundError as e:
        print(f"\nFile Error: {e}")
        print("Please check your file paths and try again.")
        
    except Exception as e:
        print(f"\nError during evaluation: {e}")
        import traceback
        traceback.print_exc()
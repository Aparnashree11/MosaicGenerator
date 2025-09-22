import gradio as gr
import numpy as np
import cv2
from PIL import Image, ImageDraw
import time
from pathlib import Path
from tile_matching_test import ProductionMosaicCreator

class GradioMosaicInterface:
    def __init__(self):
        """Initialize the Gradio interface for mosaic creation."""
        self.mosaic_creators = {}
        
        # Dataset paths - update these to your actual file paths
        self.datasets = {
            "Nature": "./title_datasets/nature.pkl",
            "Emoji": "./title_datasets/emoji.pkl", 
            "General High Res": "./title_datasets/mixed.pkl"
        }
        
        # Initialize mosaic creators for each dataset
        for name, path in self.datasets.items():
            try:
                creator = ProductionMosaicCreator()
                creator.load_tile_dataset_from_file(path)
                self.mosaic_creators[name] = creator
                print(f"Loaded {name} dataset successfully")
            except Exception as e:
                print(f"Warning: Could not load {name} dataset from {path}: {e}")
    
    def create_crop_preview(self, image, crop_x, crop_y, crop_size, zoom_level=1.0):
        """Create simple crop preview with red box."""
        if image is None:
            return None
        
        img_copy = image.copy()
        draw = ImageDraw.Draw(img_copy)
        
        width, height = image.size
        
        # Calculate crop coordinates
        crop_x_px = int((crop_x / 100.0) * width)
        crop_y_px = int((crop_y / 100.0) * height)
        crop_size_px = int((crop_size / 100.0) * min(width, height))
        
        # Ensure bounds
        crop_x_px = max(0, min(crop_x_px, width - crop_size_px))
        crop_y_px = max(0, min(crop_y_px, height - crop_size_px))
        
        # Draw simple red crop box
        draw.rectangle([
            crop_x_px, crop_y_px,
            crop_x_px + crop_size_px, crop_y_px + crop_size_px
        ], outline="red", width=3)
        
        return img_copy
    
    def apply_mosaic_zoom(self, mosaic_image, zoom_level):
        """Apply zoom to the mosaic image."""
        if mosaic_image is None:
            return None
        
        original_width, original_height = mosaic_image.size
        
        if zoom_level == 1.0:
            return mosaic_image
        
        # Calculate new dimensions
        new_width = int(original_width * zoom_level)
        new_height = int(original_height * zoom_level)
        
        # Resize image
        zoomed_image = mosaic_image.resize((new_width, new_height), Image.Resampling.LANCZOS)
        
        return zoomed_image
    
    def generate_mosaic(self, image, crop_x, crop_y, crop_size, zoom_level, grid_size, dataset_type):
        """Generate mosaic with proper return values."""
        if image is None:
            return None, None, "Please upload an image first"
        
        if dataset_type not in self.mosaic_creators:
            available = list(self.mosaic_creators.keys())
            return None, None, f"Dataset '{dataset_type}' not available. Available: {available}"
        
        try:
            # Convert PIL to numpy
            img_array = np.array(image)
            height, width = img_array.shape[:2]
            
            # Apply crop
            crop_x_px = int((crop_x / 100.0) * width)
            crop_y_px = int((crop_y / 100.0) * height)
            crop_size_px = int((crop_size / 100.0) * min(width, height))
            
            # Ensure crop bounds
            crop_x_px = max(0, min(crop_x_px, width - crop_size_px))
            crop_y_px = max(0, min(crop_y_px, height - crop_size_px))
            
            # Extract crop
            cropped_array = img_array[
                crop_y_px:crop_y_px + crop_size_px,
                crop_x_px:crop_x_px + crop_size_px
            ]
            
            # Generate mosaic
            creator = self.mosaic_creators[dataset_type]
            mosaic_array, processing_info = creator.create_mosaic(
                cropped_array,
                grid_cells=grid_size,
                tile_size=64
            )
            
            # Convert to PIL
            mosaic_pil = Image.fromarray(mosaic_array)
            
            # Create comparison
            comparison_array = creator.create_comparison_image(mosaic_array, cropped_array)
            comparison_pil = Image.fromarray(comparison_array)
            
            # Create status message
            status_msg = f"Generated in {processing_info['processing_time']:.2f}s | {dataset_type} tiles | {grid_size}x{grid_size} grid"
            
            return mosaic_pil, comparison_pil, status_msg
            
        except Exception as e:
            return None, None, f"Error: {str(e)}"
    
    def create_interface(self):
        """Create the main Gradio interface with minimal styling."""
        
        with gr.Blocks(title="Mosaic Generator") as interface:
            
            gr.Markdown("# Mosaic Generator")

            # Instructions at the top
            with gr.Accordion("Instructions", open=False):
                gr.Markdown("""
                **How to use:**
                1. Upload an image
                2. Adjust crop position and size using sliders
                3. Select grid size (16=fast, 128=detailed)
                4. Choose tile type (Nature/Emoji/General High Res)
                5. Click Generate Mosaic
                6. Download your result
                
                **Tips:** Higher grid sizes = more detail but slower processing
                """)
            
            with gr.Row():
                # Left Panel - Upload and Controls
                with gr.Column(scale=1):
                    gr.Markdown("## Image Upload & Settings")
                    
                    # Image upload
                    image_input = gr.Image(
                        label="Upload Image",
                        type="pil",
                        height=250
                    )
                    
                    # Zoom above preview
                    zoom_slider = gr.Slider(
                        minimum=0.5,
                        maximum=3.0,
                        value=1.0,
                        step=0.1,
                        label="Zoom Level"
                    )
                    
                    # Crop preview
                    image_preview = gr.Image(
                        label="Crop Preview",
                        type="pil",
                        interactive=False,
                        height=350
                    )
                    
                    # Crop controls
                    with gr.Row():
                        crop_x = gr.Slider(0, 80, 25, label="X Position (%)")
                        crop_y = gr.Slider(0, 80, 25, label="Y Position (%)")
                    
                    crop_size = gr.Slider(20, 100, 50, label="Crop Size (%)")
                    
                    # Settings
                    
                    grid_size = gr.Radio([16, 24, 32, 48, 64, 128], value=32, label="Grid Size")
                    dataset_type = gr.Radio(["Nature", "Emoji", "General High Res"], value="Nature", label="Tile Type")
                    
                    # Generate button
                    generate_btn = gr.Button("Generate Mosaic", variant="primary")
                
                # Right Panel - Mosaic Display
                with gr.Column(scale=1):
                    gr.Markdown("## Generated Mosaic")
                    
                    # Controls above mosaic
                    with gr.Row():
                        mosaic_zoom = gr.Slider(0.25, 2.0, 1.0, label="Mosaic Zoom")
                        download_btn = gr.DownloadButton("Download", variant="secondary")
                    
                    # Large mosaic display
                    mosaic_output = gr.Image(
                        label="Your Mosaic",
                        type="pil",
                        interactive=False,
                        height=600
                    )

                    mosaic_zoom.change(
                            fn=self.apply_mosaic_zoom,
                            inputs=[mosaic_output, mosaic_zoom],
                            outputs=[mosaic_output]
                    )
                    
                    # Status
                    # status_text = gr.Textbox(
                    #     label="Status",
                    #     interactive=False,
                    #     lines=1
                    # )
                    
                    # Comparison
                    comparison_output = gr.Image(
                        label="Original vs Mosaic",
                        type="pil",
                        height=200
                    )
            
            # Event handlers
            
            # Update preview when parameters change
            for component in [image_input, crop_x, crop_y, crop_size, zoom_slider]:
                component.change(
                    fn=self.create_crop_preview,
                    inputs=[image_input, crop_x, crop_y, crop_size, zoom_slider],
                    outputs=[image_preview]
                )
            
            # Generate mosaic
            generate_btn.click(
                fn=self.generate_mosaic,
                inputs=[image_input, crop_x, crop_y, crop_size, zoom_slider, grid_size, dataset_type],
                outputs=[mosaic_output, comparison_output]
            )
            
            # Download preparation
            def prepare_download(mosaic_img):
                if mosaic_img is None:
                    return None
                
                try:
                    downloads_dir = Path("downloads")
                    downloads_dir.mkdir(exist_ok=True)
                    
                    timestamp = int(time.time())
                    filename = f"mosaic_{timestamp}.png"
                    filepath = downloads_dir / filename
                    
                    mosaic_img.save(str(filepath), "PNG")
                    return str(filepath)
                    
                except Exception:
                    return None
            
            mosaic_output.change(
                fn=prepare_download,
                inputs=[mosaic_output],
                outputs=[download_btn]
            )
        
        return interface

# Main execution
if __name__ == "__main__":
        app = GradioMosaicInterface()
        demo = app.create_interface()
        demo.launch()
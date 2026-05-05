"""
Module 5: Streamlit Web App - SHOWS ALL Generated Signatures in Preview
"""

import streamlit as st
import torch
import numpy as np
from pathlib import Path
import io
import zipfile
from PIL import Image
from generate_signatures import SyntheticSignatureGenerator
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="Vanilla GAN Signature Generator",
    page_icon="✍️",
    layout="wide"
)

st.title("✍️ Vanilla GAN Synthetic Signature Generator")
st.markdown("---")

# Sidebar configuration
st.sidebar.title("Configuration")

# Checkpoint selection
checkpoint_options = {
    "Best Model": "checkpoints/best_model.pth",
    "Latest Checkpoint": "checkpoints/checkpoint_epoch_399.pth"
}

selected_checkpoint = st.sidebar.selectbox(
    "Select Model Checkpoint:",
    options=list(checkpoint_options.keys())
)

checkpoint_path = checkpoint_options.get(selected_checkpoint, "checkpoints/best_model.pth")

# Generation parameters
col1, col2 = st.sidebar.columns(2)

with col1:
    num_signatures = st.number_input(
        "Number of Signatures",
        min_value=1,
        max_value=500,
        value=64,
        step=8,
        help="ALL signatures will be shown in preview + downloaded!"
    )

with col2:
    batch_size = st.number_input(
        "Batch Size",
        min_value=1,
        max_value=128,
        value=64,
        step=1
    )

use_seed = st.sidebar.checkbox("Use Fixed Seed", value=False)
if use_seed:
    seed = st.sidebar.number_input("Random Seed", min_value=0, value=42)
else:
    seed = None

# Main content
st.subheader("Generate Synthetic Signatures")

# Check if checkpoint exists
checkpoint_path_obj = Path(checkpoint_path)
if not checkpoint_path_obj.exists():
    st.error(f"❌ Checkpoint not found: {checkpoint_path}")
else:
    if st.button("🚀 Generate Signatures", key="generate_btn", type="primary"):
        try:
            with st.spinner("Loading model..."):
                generator = SyntheticSignatureGenerator(
                    checkpoint_path=checkpoint_path,
                    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
                )

            with st.spinner(f"Generating {num_signatures} signatures..."):
                if use_seed and seed is not None:
                    images = generator.generate_with_seed(num_samples=num_signatures, seed=seed)
                else:
                    images = generator.generate(num_samples=num_signatures, batch_size=batch_size)

            st.success(f"✅ Generated **{len(images)}** signatures!")

            # ✅ SHOW ALL IMAGES IN PREVIEW
            st.markdown("---")
            st.subheader(f"🖼️ ALL {len(images)} Generated Signatures")

            # Dynamic grid based on number of images
            if len(images) <= 16:
                cols = st.columns(4)
                images_per_row = 4
            elif len(images) <= 36:
                cols = st.columns(6)
                images_per_row = 6
            elif len(images) <= 64:
                cols = st.columns(8)
                images_per_row = 8
            else:
                cols = st.columns(10)
                images_per_row = 10

            for idx in range(len(images)):
                img = images[idx]

                # Remove channel dimension
                if len(img.shape) == 3 and img.shape[0] == 1:
                    img = img.squeeze(0)

                # Denormalize for display
                img_display = (img + 1) / 2.0
                img_display = np.clip(img_display, 0, 1)

                with cols[idx % images_per_row]:
                    st.image(img_display, caption=f"S{idx+1}", width=120)


            # Download options
            st.markdown("---")
            st.subheader("💾 Download Generated Signatures")

            col_download1, col_download2 = st.columns(2)

            # ZIP download
            with col_download1:
                if st.button("📦 Download ZIP (PNG Images)", key="download_zip"):
                    with st.spinner("Creating ZIP..."):
                        zip_buffer = io.BytesIO()
                        with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
                            for idx, img in enumerate(images):
                                if len(img.shape) == 3 and img.shape[0] == 1:
                                    img = img.squeeze(0)
                                img_norm = ((img + 1) / 2.0 * 255).astype(np.uint8)
                                pil_img = Image.fromarray(img_norm, mode='L')
                                img_buffer = io.BytesIO()
                                pil_img.save(img_buffer, format='PNG')
                                zip_file.writestr(f"signature_{idx:05d}.png", img_buffer.getvalue())
                        zip_buffer.seek(0)
                        
                        st.download_button(
                            label=f"⬇️ ZIP ({len(images)} PNGs)",
                            data=zip_buffer.getvalue(),
                            file_name=f"signatures_{len(images)}.zip",
                            mime="application/zip"
                        )

            # NPY download
            with col_download2:
                if st.button("💾 Download NPY (Training Data)", key="download_npy"):
                    npy_buffer = io.BytesIO()
                    np.save(npy_buffer, images)
                    npy_buffer.seek(0)
                    
                    st.download_button(
                        label=f"⬇️ NPY ({len(images)} tensors)",
                        data=npy_buffer.getvalue(),
                        file_name=f"signatures_{len(images)}.npy",
                        mime="application/octet-stream"
                    )

            # Statistics
            st.markdown("---")
            st.subheader("📊 Statistics")
            
            col1, col2, col3, col4 = st.columns(4)
            with col1: st.metric("Total Signatures", len(images))
            with col2: st.metric("Image Size", f"{images.shape[2]}×{images.shape[3]}")
            with col3: st.metric("Shape", str(images.shape))
            with col4: st.metric("Pixel Range", f"[{images.min():.3f}, {images.max():.3f}]")

        except Exception as e:
            st.error(f"❌ Error: {str(e)}")
            logger.error(f"Error: {e}")

st.markdown("---")
st.caption("Vanilla GAN Signature Generator © 2025")

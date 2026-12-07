# qianqian-idl: headless HumanEgo training + MuJoCo sim evaluation (EGL, no display)
ARG BASE=pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime
# RTX 5090 (sm_120): docker build --build-arg BASE=pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime
FROM ${BASE}

ENV DEBIAN_FRONTEND=noninteractive \
    MUJOCO_GL=egl PYOPENGL_PLATFORM=egl \
    NVIDIA_DRIVER_CAPABILITIES=all \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/workspace/.hf_cache

RUN apt-get update && apt-get install -y --no-install-recommends \
        libegl1 libgl1 libgles2 libglvnd0 libglx0 libopengl0 libglib2.0-0 \
        ffmpeg git tmux rsync wget ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# NVIDIA EGL vendor file so libglvnd finds the driver's EGL inside the container
RUN mkdir -p /usr/share/glvnd/egl_vendor.d && \
    printf '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}\n' \
      > /usr/share/glvnd/egl_vendor.d/10_nvidia.json

RUN pip install --no-cache-dir \
        "numpy<2.1" scipy scikit-learn scikit-image pandas \
        opencv-python-headless pillow imageio imageio-ffmpeg trimesh \
        einops timm roma pyquaternion \
        omegaconf pyyaml python-box pydantic \
        "huggingface-hub>=0.23" "brotli>=1.2" wandb accelerate safetensors \
        tqdm rich python-dotenv requests matplotlib seaborn \
        mujoco==3.16.0 pytest onnx onnxruntime

WORKDIR /workspace/HumanEgo
CMD ["bash"]

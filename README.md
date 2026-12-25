<!-- SECOURSES:START -->
<div align="center">

# DreamBooth Google Colab Notebook: Train Stable Diffusion 1.5 on a T4

**A Colab notebook that trains Stable Diffusion 1.5 on your own photos with DreamBooth, in about 10 GB of VRAM, and converts the result to a .ckpt file.**

<a href="https://www.patreon.com/c/SECourses"><img src="https://img.shields.io/badge/Patreon-Get%20the%20files-F96854?style=for-the-badge&amp;logo=patreon&amp;logoColor=white" alt="SECourses on Patreon"></a>
<a href="https://furkangozukara.com/"><img src="https://img.shields.io/badge/Guide-furkangozukara.com-0EA5E9?style=for-the-badge&amp;logo=readthedocs&amp;logoColor=white" alt="Guide on furkangozukara.com"></a>
<a href="https://www.youtube.com/watch?v=mnCY8uM7E50"><img src="https://img.shields.io/badge/YouTube-SECourses-C50C0C?style=for-the-badge&amp;logo=youtube&amp;logoColor=white" alt="SECourses video tutorial on YouTube"></a>
<a href="https://discord.com/servers/software-engineering-courses-secourses-772774097734074388"><img src="https://img.shields.io/badge/Discord-Community-5865F2?style=for-the-badge&amp;logo=discord&amp;logoColor=white" alt="SECourses Discord community"></a>

</div>

> [!IMPORTANT]
> **SECourses keeps this copy for its Patreon members.** Our own 1-click installers, apps and updates are on Patreon: **[SECourses on Patreon](https://www.patreon.com/c/SECourses)**
>
> Questions? Ask me through [the About page of furkangozukara.com](https://furkangozukara.com/about/).
>
> Original project: [ShivamShrirao/diffusers](https://github.com/ShivamShrirao/diffusers)

This repository contains one Google Colab notebook for DreamBooth training. It is a copy of the well-known notebook from [ShivamShrirao/diffusers](https://github.com/ShivamShrirao/diffusers), published here in January 2023 as a fixed version. It installs fixed versions of Torch, CUDA and xFormers.

The notebook is kept as a reference for the 2022 and 2023 videos below, which explain the original notebook cell by cell. Colab has changed its Python version since then, so the pinned packages may no longer install.

To train a person or a style today, use the free [Kohya GUI Kaggle notebook](https://www.patreon.com/posts/88397937) for SD 1.5 and SDXL, or the [FLUX training configs](https://www.patreon.com/posts/112099700).

## 📺 Video tutorials

<table>
<tr>
<td width="50%" align="center" valign="top"><a href="https://www.youtube.com/watch?v=mnCY8uM7E50"><img src="https://img.youtube.com/vi/mnCY8uM7E50/maxresdefault.jpg" width="100%" alt="Free AI Avatars of Your Own Face: I Trained Stable Diffusion on My Selfies (DreamBooth, 2022)"></a><br><a href="https://www.youtube.com/watch?v=mnCY8uM7E50"><b>Free AI Avatars of Your Own Face: I Trained Stable Diffusion on My Selfies (DreamBooth, 2022)</b></a><br><a href="https://furkangozukara.com/videos/transform-your-selfie-into-a-stunning-ai-avatar-with-stable-diffusion/">Chapters, notes and transcript</a></td>
<td width="50%" align="center" valign="top"><a href="https://www.youtube.com/watch?v=kIyqAdd_i10"><img src="https://img.youtube.com/vi/kIyqAdd_i10/maxresdefault.jpg" width="100%" alt="Don&#x27;t Lose Your Colab DreamBooth Training: Continue, Copy and Download It (Stable Diffusion, 2023)"></a><br><a href="https://www.youtube.com/watch?v=kIyqAdd_i10"><b>Don&#x27;t Lose Your Colab DreamBooth Training: Continue, Copy and Download It (Stable Diffusion, 2023)</b></a><br><a href="https://furkangozukara.com/videos/stable-diffusion-google-colab-continue-directory-transfer-clone/">Chapters, notes and transcript</a></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="https://www.youtube.com/watch?v=2yGGorOxtbA"><img src="https://img.youtube.com/vi/2yGGorOxtbA/maxresdefault.jpg" width="100%" alt="Skip the Training: Generate Images With SD 2.1, 1.5 and Custom Models in the DreamBooth Colab (2022)"></a><br><a href="https://www.youtube.com/watch?v=2yGGorOxtbA"><b>Skip the Training: Generate Images With SD 2.1, 1.5 and Custom Models in the DreamBooth Colab (2022)</b></a><br><a href="https://furkangozukara.com/videos/how-to-use-sd-2-1-custom-models-on-google-colab-for-training-with/">Chapters, notes and transcript</a></td>
<td width="50%" align="center" valign="top"><a href="https://www.youtube.com/watch?v=16-b1AjvyBE"><img src="https://img.youtube.com/vi/16-b1AjvyBE/maxresdefault.jpg" width="100%" alt="No Strong GPU? Train SDXL DreamBooth for Free on Kaggle, 30 GPU Hours a Week (2023 Tutorial)"></a><br><a href="https://www.youtube.com/watch?v=16-b1AjvyBE"><b>No Strong GPU? Train SDXL DreamBooth for Free on Kaggle, 30 GPU Hours a Week (2023 Tutorial)</b></a><br><a href="https://furkangozukara.com/videos/no-strong-gpu-train-sdxl-dreambooth-for-free-on-kaggle-30-gpu-hours-a/">Chapters, notes and transcript</a></td>
</tr>
</table>

## Open the notebook

[Open DreamBooth_Stable_Diffusion.ipynb in Google Colab](https://github.com/FurkanGozukara/Stable-Diffusion-Dreambooth-Training/blob/main/DreamBooth_Stable_Diffusion.ipynb) from its GitHub page, then choose a GPU runtime.

## What the notebook does

1. Checks the GPU and installs Torch 1.12.1 for CUDA 11.6, the training script and xFormers.
2. Signs in to Hugging Face with your own token and can store the weights in Google Drive.
3. Sets the instance prompt, the class prompt and the image folders. You can add more than one concept.
4. Uploads your photos and trains with prior preservation. The example uses 800 steps, a learning rate of 1e-6 and 50 class images.
5. Shows a grid of sample images from the saved checkpoints.
6. Converts the weights to a `.ckpt` file for web interfaces such as Automatic1111.
7. Generates images in the notebook or in a small Gradio page.

`Info` is an empty file. All the code is in the notebook.

## 📖 Guides on furkangozukara.com

- [AI Model Training Tutorials: LoRA, DreamBooth & Fine-Tuning (Kohya, OneTrainer)](https://furkangozukara.com/playlists/master-stable-diffusion-dreambooth/): Train AI image and video models on your own photos: LoRA training, DreamBooth and full fine-tuning for Stable Diffusion, SDXL, FLUX, Qwen Image, Wan and more.
- [SD 1.5 & SDXL DreamBooth and LoRA Training: Full Newbie Workflow](https://furkangozukara.com/apps/sd-1-5-sdxl-dreambooth-and-lora-training-full-newbie-workflow/): Stable Diffusion training workflow for newbies, built from 120+ SDXL and 70+ SD 1.5 trainings: Kohya, regularization images and ADetailer.
- [How to Train a LoRA on a Low VRAM GPU (6 GB and 8 GB)](https://furkangozukara.com/guides/train-lora-on-low-vram-gpu/): Train LoRA on low VRAM GPU cards with 6 GB or 8 GB. See which models and trainers fit, how block swap and FP8 cut VRAM, and how to free VRAM before you start.
- [LoRA and Fine-Tuning Training: Kohya, Musubi Tuner, OneTrainer, AI Toolkit](https://furkangozukara.com/topics/lora-training/): Train your own LoRAs and full checkpoints (FLUX, Qwen Image, Wan, SDXL, SD 1.5): 1-click trainer installers, the best configs, full tutorials and our training research.

## 🧩 Related SECourses apps and posts

- **[Stable Diffusion AI Avatars From Your Selfies: Free Lensa Alternative](https://www.patreon.com/posts/75970805)**: Stable Diffusion DreamBooth turns your selfies into stunning AI avatars for free in Google Colab, better than Lensa and with your photos kept private. ([guide](https://furkangozukara.com/apps/stable-diffusion-ai-avatars-from-your-selfies-free-lensa-alternative/))
- **[Kohya GUI Kaggle Notebook: Free SD 1.5 & SDXL Training on Dual T4 GPUs](https://www.patreon.com/posts/88397937)**: Kohya GUI Kaggle notebook trains Stable Diffusion 1.5 and SDXL LoRA or DreamBooth models for free on a Kaggle account, on a single T4 or dual T4 GPUs. ([guide](https://furkangozukara.com/apps/kohya-gui-kaggle-notebook-free-sd-1-5-sdxl-training-on-dual-t4-gpus/))
- **[Kohya FLUX Fine Tuning / DreamBooth Training Tutorial: Windows & Cloud](https://www.patreon.com/posts/112099700)**: Kohya FLUX full fine tuning / DreamBooth trains full checkpoints with configs for GPUs with as low as 8 GB VRAM, all using Torch Compile on Windows and Linux. ([guide](https://furkangozukara.com/apps/kohya-flux-fine-tuning-dreambooth-training-tutorial-windows-cloud/))

## ❓ Questions and answers

**How much VRAM does DreamBooth for SD 1.5 need?**

The table in the notebook lists 9.92 GB with FP16, 8-bit Adam and gradient checkpointing at 512x512 on a Tesla T4.

**How do I use my trained model in Automatic1111?**

Run the conversion cell. It writes a `model.ckpt` file, about 2 GB in FP16, that you copy into the Stable Diffusion model folder of the web UI.

**How can I continue or copy a Colab training?**

Save the weights to Google Drive and point the weights folder at that checkpoint. The second video above shows it step by step.

**Is there a free way to train SDXL?**

Yes. The Kaggle tutorial above trains SDXL DreamBooth with Kohya on Kaggle's free weekly GPU hours.

## 🔗 SECourses links

[Patreon](https://www.patreon.com/c/SECourses) · [furkangozukara.com](https://furkangozukara.com/) · [YouTube](https://www.youtube.com/@SECourses) · [Discord](https://discord.com/servers/software-engineering-courses-secourses-772774097734074388) · [Stable Diffusion and generative AI hub](https://github.com/FurkanGozukara/Stable-Diffusion) · [About Dr. Furkan Gözükara](https://furkangozukara.com/about/)

<!-- SECOURSES:END -->
